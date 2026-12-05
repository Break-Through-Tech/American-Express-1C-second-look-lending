// Demo mode: show only what runs the team's pipeline (Business → Work queue, Statistics, case reviews).
// Hidden while true: the Applicant form, the Dashboard, the Policy lab, the Tech team pages and Help. Those use the
// app's own models and policy, so their numbers differ from the team's results. Set to false to bring them all back.
export const DEMO_MODE = true

export const HIDDEN_IN_DEMO = ['/apply', '/help', '/tech', '/business/policy']
// '/business' (the Dashboard) is matched exactly, since the Business pages that stay live under it
export const HIDDEN_EXACT_IN_DEMO = ['/business']

export function shownInDemo(path) {
  if (!DEMO_MODE) return true
  if (HIDDEN_EXACT_IN_DEMO.includes(path)) return false
  return !HIDDEN_IN_DEMO.some((p) => path === p || path.startsWith(p + '/'))
}
