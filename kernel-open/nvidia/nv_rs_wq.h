/* SPDX-License-Identifier: MIT */
/* Shared Linux 6.19+/7.x workqueue compatibility wrappers.
 *
 * Linux 6.19+/7.x deprecated direct uses of system_wq and system_unbound_wq in
 * favor of system_percpu_wq and system_dfl_wq (probed in compat_probes.mk).
 */
#ifndef NV_RS_WQ_H
#define NV_RS_WQ_H

#include <linux/workqueue.h>

#ifdef NV_RS_HAVE_SYSTEM_DFL_WQ
#define NV_RS_SYSTEM_DFL_WQ system_dfl_wq
#else
#define NV_RS_SYSTEM_DFL_WQ system_unbound_wq
#endif

#ifdef NV_RS_HAVE_SYSTEM_PERCPU_WQ
#define NV_RS_SYSTEM_PERCPU_WQ system_percpu_wq
#else
#define NV_RS_SYSTEM_PERCPU_WQ system_wq
#endif

#endif /* NV_RS_WQ_H */
