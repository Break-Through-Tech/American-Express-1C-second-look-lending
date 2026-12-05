// Demo mode: show only what runs the team's pipeline (Business → Work queue, Dashboard, Statistics, case reviews).
// Hidden while true: the Applicant form, the Policy lab, the Tech team pages and Help. Those use the app's own models
// and policy, so their numbers differ from the team's results. Set to false to bring them all back.
export const DEMO_MODE = true

export const HIDDEN_IN_DEMO = ['/apply', '/help', '/tech', '/business/policy']

export function shownInDemo(path) {
  if (!DEMO_MODE) return true
  return !HIDDEN_IN_DEMO.some((p) => path === p || path.startsWith(p + '/'))
}
