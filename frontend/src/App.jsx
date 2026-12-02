import React, { useEffect, useState } from 'react'
import { get, post } from './api'
import { Bars, Stat } from './ui'

const usd = (v) => `$${v.toFixed(v < 0.01 ? 6 : 4)}`

export default function App() {
  const [config, setConfig] = useState(null)
  const [stats, setStats] = useState(null)
  const [feature, setFeature] = useState('support')
  const [prompt, setPrompt] = useState('What are your opening hours?')
  const [tier, setTier] = useState('auto')
  const [reply, setReply] = useState(null)
  const [error, setError] = useState('')

  const refresh = () => get('/stats').then(setStats)
  useEffect(() => { get('/config').then(setConfig); refresh() }, [])

  async function send(e) {
    e.preventDefault(); setError('')
    try {
      setReply(await post('/chat', { feature, tier, messages: [{ role: 'user', content: prompt }] }))
      refresh()
    } catch (err) { setError(err.message) }
  }

  return (
    <div className="page">
      <h1>LLM Cost Gateway</h1>
      <p className="sub">Routes each request to a cheap or expensive model, caches repeats and reworded repeats (Chroma), and reports spend per feature.</p>
      {config?.uses_mock && <p className="banner">Using the built-in mock model and example prices from prices.yaml. Costs shown are illustrative, not real.</p>}
      <form className="card" onSubmit={send}>
        <div className="row">
          <label>Feature <input value={feature} onChange={(e) => setFeature(e.target.value)} style={{ width: 130 }} /></label>
          <label>Tier <select value={tier} onChange={(e) => setTier(e.target.value)}>
            <option value="auto">auto</option>
            {config && Object.keys(config.tiers).map((t) => <option key={t}>{t}</option>)}
          </select></label>
        </div>
        <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} aria-label="Prompt" />
        <div className="row">
          <button>Send</button>
          <button type="button" className="ghost" onClick={() => post('/replay-sample', {}).then(setStats)}>Replay sample prompts</button>
          <button type="button" className="ghost" onClick={() => post('/reset', {}).then(() => { setReply(null); refresh() })}>Reset</button>
        </div>
        {error && <p className="error">{error}</p>}
      </form>
      {reply && (
        <div className="card">
          <div className="row">
            <span className="tag">{reply.model}</span>
            <span className="tag">{reply.cache ? `${reply.cache} cache hit` : 'fresh call'}</span>
            <span className="sub">Routed because: {reply.reason}. Cost {usd(reply.cost_usd)}, {reply.latency_ms.toFixed(1)} ms.</span>
          </div>
          {reply.matched_prompt && <p className="sub">Reused the answer to a similar earlier prompt: "{reply.matched_prompt}"</p>}
          <p>{reply.reply}</p>
        </div>
      )}
      {stats && stats.requests > 0 && (
        <>
          <div className="card row">
            <Stat label="Requests" value={stats.requests} />
            <Stat label="Spent" value={usd(stats.spent_usd)} />
            <Stat label="Without gateway" value={usd(stats.baseline_usd)} />
            <Stat label="Saved" value={`${stats.saved_percent.toFixed(0)}%`} />
            <Stat label="Cache hit rate" value={`${(stats.cache_hit_rate * 100).toFixed(0)}%`} />
            <Stat label="Exact / semantic hits" value={`${stats.exact_hits} / ${stats.semantic_hits}`} />
          </div>
          <div className="grid">
            <div className="card"><h2>Spend by feature</h2>
              <Bars rows={stats.by_feature.map((f) => ({ label: `${f.feature} (${f.requests})`, value: f.cost_usd }))} format={usd} />
            </div>
            <div className="card"><h2>Requests by tier</h2>
              <Bars rows={stats.by_tier.map((t) => ({ label: t.tier, value: t.requests }))} />
            </div>
          </div>
        </>
      )}
    </div>
  )
}
