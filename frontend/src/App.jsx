import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { SimpleLayout, WorkspaceLayout } from './components/Layout.jsx'
import Home from './pages/Home.jsx'
import Help from './pages/Help.jsx'
import Apply from './pages/applicant/Apply.jsx'
import Portal from './pages/applicant/Portal.jsx'
import Decision from './pages/applicant/Decision.jsx'
import Dashboard from './pages/business/Dashboard.jsx'
import PolicyLab from './pages/business/PolicyLab.jsx'
import Statistics from './pages/business/Statistics.jsx'
import WorkQueue from './pages/business/WorkQueue.jsx'
import ReviewCase from './pages/business/ReviewCase.jsx'
import Overview from './pages/tech/Overview.jsx'
import Insights from './pages/tech/Insights.jsx'
import Train from './pages/tech/Train.jsx'
import Models from './pages/tech/Models.jsx'
import { DEMO_MODE } from './demo.js'

// Old links (before the three workspaces) still work, query string included
function Moved({ to }) {
  const { search } = useLocation()
  return <Navigate to={to + search} replace />
}

// Pages hidden in demo mode send visitors to the Work queue instead
const live = (element) => (DEMO_MODE ? <Navigate to="/business/pipeline" replace /> : element)

export default function App() {
  return (
    <Routes>
      <Route element={<SimpleLayout />}>
        <Route path="/" element={<Home />} />
        <Route path="/apply" element={live(<Apply />)} />
        <Route path="/apply/status" element={live(<Portal />)} />
        <Route path="/apply/:caseId" element={live(<Decision />)} />
      </Route>
      <Route element={<SimpleLayout wide />}>
        <Route path="/help" element={live(<Help />)} />
      </Route>

      <Route element={<WorkspaceLayout workspaceId="business" subtitle="Profit, fairness and the lending policy" />}>
        <Route path="/business" element={live(<Dashboard />)} />
        <Route path="/business/policy" element={live(<PolicyLab />)} />
        <Route path="/business/statistics" element={<Statistics />} />
        <Route path="/business/pipeline" element={<WorkQueue />} />
        <Route path="/business/review/:caseId" element={<ReviewCase />} />
      </Route>

      {!DEMO_MODE && (
        <Route element={<WorkspaceLayout workspaceId="tech" subtitle="Data, training and model quality" />}>
          <Route path="/tech" element={<Overview />} />
          <Route path="/tech/insights" element={<Insights />} />
          <Route path="/tech/train" element={<Train />} />
          <Route path="/tech/models" element={<Models />} />
        </Route>
      )}
      {DEMO_MODE && <Route path="/tech/*" element={<Navigate to="/business/pipeline" replace />} />}

      <Route path="/insights" element={<Moved to="/tech/insights" />} />
      <Route path="/train" element={<Moved to="/tech/train" />} />
      <Route path="/models" element={<Moved to="/tech/models" />} />
      <Route path="/policy" element={<Moved to="/business/policy" />} />
      <Route path="/applicant" element={<Moved to="/business/pipeline" />} />
      <Route path="/business/cases" element={<Moved to="/business/pipeline" />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
