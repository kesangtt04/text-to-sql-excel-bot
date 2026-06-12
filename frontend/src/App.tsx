import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom'
import TeachPage from './pages/TeachPage'
import TestPage from './pages/TestPage'

export default function App() {
  return (
    <BrowserRouter>
      <nav className="app-nav">
        <span className="logo">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/>
          </svg>
          Teach &amp; Test SQL
        </span>
        <NavLink to="/" end>Teach</NavLink>
        <NavLink to="/test">Test</NavLink>
      </nav>
      <main className="main-content">
        <Routes>
          <Route path="/" element={<TeachPage />} />
          <Route path="/test" element={<TestPage />} />
        </Routes>
      </main>
    </BrowserRouter>
  )
}
