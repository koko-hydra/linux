// SPDX-License-Identifier: GPL-2.0+
/*
 * RCU-based infrastructure for lightweight reader-writer locking
 *
 * Copyright (c) 2015, Red Hat, Inc.
 *
 * Author: Ivan Gridnev <koko.loko.939.ono@gmail.com>
 */

#include <linux/rcu_sync.h>
#include <linux/sched.h>

enum { GP_IDLE = 0, GP_ENTER, GP_PASSED, GP_EXIT, GP_REPLAY };

#define	rss_lock	gp_wait.lock

/**
 * rcu_sync_init() - Initialize an rcu_sync structure
 * @rsp: Pointer to rcu_sync structure to be initialized
 */
void rcu_sync_init(struct rcu_sync *rsp)
{
	memset(rsp, 0, sizeof(*rsp));
	init_waitqueue_head(&rsp->gp_wait);
}

static void rcu_sync_func(struct rcu_head *rhp);

static void rcu_sync_call(struct rcu_sync *rsp)
{
	call_rcu_hurry(&rsp->cb_head, rcu_sync_func);
}

/**
 * rcu_sync_func() - Callback function managing reader access to fastpath
 * @rhp: Pointer to rcu_head in rcu_sync structure to use for synchronization
 *
 * This function is passed to call_rcu() function by rcu_sync_enter() and
 * rcu_sync_exit(), so that it is invoked after a grace period following the
 * that invocation of enter/exit.
 */
static void rcu_sync_func(struct rcu_head *rhp)
{
	struct rcu_sync *rsp = container_of(rhp, struct rcu_sync, cb_head);
	unsigned long flags;

	spin_lock_irqsave(&rsp->rss_lock, flags);

	/*
	 * IMPROVEMENT: single invariant check inside the lock instead of
	 * two separate READ_ONCE() WARNs outside the lock. The original
	 * form was racy for diagnostics and could fire spuriously if the
	 * state changed concurrently. Callback is only ever queued from
	 * GP_EXIT or GP_REPLAY paths, so anything else is a bug.
	 */
	WARN_ON_ONCE(rsp->gp_state != GP_EXIT &&
		     rsp->gp_state != GP_REPLAY);

	if (rsp->gp_count) {
		/*
		 * We're at least a GP after the GP_IDLE->GP_ENTER transition.
		 */
		WRITE_ONCE(rsp->gp_state, GP_PASSED);
		wake_up_locked(&rsp->gp_wait);
	} else if (rsp->gp_state == GP_REPLAY) {
		/*
		 * A new rcu_sync_exit() has happened; requeue the callback to
		 * catch a later GP.
		 *
		 * IMPORTANT: keep rcu_sync_call() under the same lock as
		 * WRITE_ONCE(GP_EXIT). Moving it outside opens a window
		 * between GP_EXIT and the actual callback enqueue; a
		 * concurrent rcu_sync_dtor() could then finish rcu_barrier()
		 * before the replay callback is queued, causing a UAF.
		 */
		WRITE_ONCE(rsp->gp_state, GP_EXIT);
		rcu_sync_call(rsp);
	} else {
		/*
		 * We're at least a GP after the last rcu_sync_exit(); everybody
		 * will now have observed the write side critical section.
		 * Let 'em rip!
		 */
		WRITE_ONCE(rsp->gp_state, GP_IDLE);
	}

	spin_unlock_irqrestore(&rsp->rss_lock, flags);
}

/**
 * rcu_sync_enter() - Force readers onto slowpath
 * @rsp: Pointer to rcu_sync structure to use for synchronization
 */
void rcu_sync_enter(struct rcu_sync *rsp)
{
	int gp_state;

	/*
	 * IMPROVEMENT: mark the function as sleepable. synchronize_rcu()
	 * and wait_event() both sleep; without this annotation a caller
	 * from atomic context only fails deep inside wait_event() with a
	 * much less obvious splat.
	 */
	might_sleep();

	spin_lock_irq(&rsp->rss_lock);
	gp_state = READ_ONCE(rsp->gp_state);
	if (gp_state == GP_IDLE) {
		WRITE_ONCE(rsp->gp_state, GP_ENTER);
		WARN_ON_ONCE(rsp->gp_count);
		/*
		 * Note that we could simply do rcu_sync_call(rsp) here and
		 * avoid the "if (gp_state == GP_IDLE)" block below.
		 *
		 * However, synchronize_rcu() can be faster if rcu_expedited
		 * or rcu_blocking_is_gp() is true.
		 */
	}
	rsp->gp_count++;
	spin_unlock_irq(&rsp->rss_lock);

	if (gp_state == GP_IDLE) {
		/*
		 * See the comment above, this simply does the "synchronous"
		 * call_rcu(rcu_sync_func) which does GP_ENTER -> GP_PASSED.
		 *
		 * OPTIMIZATION: inline the post-GP state transition instead
		 * of calling rcu_sync_func(&rsp->cb_head). On this path the
		 * state is guaranteed to still be GP_ENTER (no callback is
		 * queued and nobody else can change it), so the GP_REPLAY
		 * branch is unreachable. Saves one indirect call and one
		 * state check per idle-to-enter transition.
		 */
		synchronize_rcu();

		spin_lock_irq(&rsp->rss_lock);
		if (rsp->gp_count) {
			WRITE_ONCE(rsp->gp_state, GP_PASSED);
			wake_up_locked(&rsp->gp_wait);
		} else {
			/*
			 * All rcu_sync_exit() calls arrived while the GP was
			 * in flight; no readers are left to keep on slowpath.
			 */
			WRITE_ONCE(rsp->gp_state, GP_IDLE);
		}
		spin_unlock_irq(&rsp->rss_lock);
		return;
	}

	wait_event(rsp->gp_wait,
		   READ_ONCE(rsp->gp_state) >= GP_PASSED);
}

/**
 * rcu_sync_exit() - Allow readers back onto fast path after grace period
 * @rsp: Pointer to rcu_sync structure to use for synchronization
 */
void rcu_sync_exit(struct rcu_sync *rsp)
{
	unsigned long flags;

	if (WARN_ON_ONCE(READ_ONCE(rsp->gp_state) == GP_IDLE))
		return;

	spin_lock_irqsave(&rsp->rss_lock, flags);

	/*
	 * IMPROVEMENT: return immediately after the WARN instead of
	 * letting the code decrement gp_count to -1. The original
	 * "WARN_ON_ONCE(gp_count == 0); --gp_count;" pattern corrupts
	 * the counter and leaves the state machine in an invalid state
	 * on a double exit(), which then turns into a hang or a bogus
	 * wait_event() success later.
	 */
	if (WARN_ON_ONCE(rsp->gp_count == 0)) {
		spin_unlock_irqrestore(&rsp->rss_lock, flags);
		return;
	}

	if (!--rsp->gp_count) {
		if (rsp->gp_state == GP_PASSED) {
			WRITE_ONCE(rsp->gp_state, GP_EXIT);
			/*
			 * Keep rcu_sync_call() under the lock: the
			 * GP_PASSED -> GP_EXIT transition and the callback
			 * enqueue must be atomic with respect to
			 * rcu_sync_dtor(), which is allowed to run
			 * concurrently with a previous exit()'s callback.
			 */
			rcu_sync_call(rsp);
		} else if (rsp->gp_state == GP_EXIT) {
			WRITE_ONCE(rsp->gp_state, GP_REPLAY);
		}
		/*
		 * GP_ENTER: exit() arrived while the first enter()'s
		 * synchronize_rcu() is still running. rcu_sync_enter()
		 * will notice gp_count == 0 and reset to GP_IDLE itself.
		 */
	}

	spin_unlock_irqrestore(&rsp->rss_lock, flags);
}

/**
 * rcu_sync_dtor() - Clean up an rcu_sync structure
 * @rsp: Pointer to rcu_sync structure to be cleaned up
 */
void rcu_sync_dtor(struct rcu_sync *rsp)
{
	unsigned long flags;
	int gp_state;

	/*
	 * IMPROVEMENT: rcu_barrier() below sleeps; annotate the function
	 * so misuse from atomic context is caught early and explicitly.
	 */
	might_sleep();

	spin_lock_irqsave(&rsp->rss_lock, flags);
	gp_state = READ_ONCE(rsp->gp_state);

	/*
	 * IMPROVEMENT: bail out instead of only WARN'ing and continuing
	 * with an active user. The original code would proceed to
	 * rcu_barrier() and leave the structure in an undefined state
	 * when gp_count != 0 or gp_state == GP_PASSED.
	 */
	if (WARN_ON_ONCE(rsp->gp_count || gp_state == GP_PASSED)) {
		spin_unlock_irqrestore(&rsp->rss_lock, flags);
		return;
	}

	/*
	 * GP_REPLAY -> GP_EXIT: make the pending replay callback move
	 * straight to GP_IDLE instead of re-arming another GP.
	 */
	if (gp_state == GP_REPLAY)
		WRITE_ONCE(rsp->gp_state, GP_EXIT);

	spin_unlock_irqrestore(&rsp->rss_lock, flags);

	if (gp_state != GP_IDLE) {
		rcu_barrier();
		WARN_ON_ONCE(READ_ONCE(rsp->gp_state) != GP_IDLE);
	}
}
