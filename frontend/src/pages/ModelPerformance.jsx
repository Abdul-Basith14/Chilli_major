import { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import StatusBadge from '../components/StatusBadge.jsx'
import { fetchModelStatus, fetchModelMetrics, fetchGradcamExamples } from '../services/api.js'

function MetricRow({ label, value, highlight = false }) {
  return (
    <div className="flex items-center justify-between py-2.5 border-b border-surface-700/60 last:border-0">
      <span className="text-xs text-ink-400">{label}</span>
      <span className={`text-xs font-mono font-semibold ${highlight ? 'text-primary-400' : 'text-ink-200'}`}>
        {value !== null && value !== undefined
          ? typeof value === 'number'
            ? value.toFixed(4)
            : value
          : 'N/A'}
      </span>
    </div>
  )
}

export default function ModelPerformance() {
  const [modelStatus, setModelStatus] = useState(null)
  const [metrics, setMetrics] = useState(null)
  const [gradcamExamples, setGradcamExamples] = useState([])
  const [gradcamFilter, setGradcamFilter] = useState('all')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    async function loadData() {
      try {
        const [statusRes, metricsRes, gradcamRes] = await Promise.all([
          fetchModelStatus().catch(() => null),
          fetchModelMetrics().catch(() => null),
          fetchGradcamExamples().catch(() => null),
        ])
        setModelStatus(statusRes)
        setMetrics(metricsRes)
        setGradcamExamples(gradcamRes?.examples || [])
      } finally {
        setLoading(false)
      }
    }
    loadData()
  }, [])

  const hasMetrics = metrics?.status === 'ready'
  const expA = metrics?.exp_a
  const expB = metrics?.exp_b
  const testRes = metrics?.test_results
  const audit = metrics?.audit
  const binaryEval = metrics?.binary
  const multiclassEval = metrics?.multiclass
  const ftirEval = metrics?.ftir
  const binaryBenchmark = metrics?.binary_benchmark
  const deployedBinary =
    binaryBenchmark?.candidates?.find((c) => c.id === binaryBenchmark.winner_id) || null
  const filteredGradcam = gradcamExamples.filter(
    (item) => gradcamFilter === 'all' || item.mode === gradcamFilter,
  )

  return (
    <div className="max-w-4xl mx-auto animate-fade-in space-y-8">
      {/* Header */}
      <header>
        <h2 className="text-2xl font-bold text-ink-100">Model Performance</h2>
        <p className="text-sm text-ink-500 mt-1">
          Evaluated Binary, 19-Class, and ATR-FTIR Models · Leak-Free Architecture Benchmark
        </p>
      </header>

      {/* Model status summary */}
      <div className="glass-card rounded-xl p-6 flex flex-col sm:flex-row items-start sm:items-center gap-4">
        <div className="w-12 h-12 rounded-full bg-surface-700/60 flex items-center justify-center shrink-0">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.6} className="w-6 h-6 text-primary-400">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </div>
        <div className="flex-1">
          <div className="flex items-center gap-2 mb-1">
            <p className="text-sm font-semibold text-ink-200">
              {hasMetrics ? 'Model Trained & Ready' : 'Model Status'}
            </p>
            <StatusBadge status={modelStatus?.status || (hasMetrics ? 'ready' : 'not_trained')} size="sm" />
          </div>
          <p className="text-xs text-ink-500 leading-relaxed">
            {hasMetrics
              ? `ResNet18 binary classifier trained on Dataset I. Controlled experiments evaluated unweighted loss (Exp A) vs class-weighted loss (Exp B).`
              : 'No trained model checkpoint found yet. Run Phase 2 training to populate metrics.'}
          </p>
        </div>
      </div>

      {/* Leakage audit callout */}
      {audit && (
        <div className="glass-card rounded-xl p-5 border border-primary-500/20 bg-primary-500/5">
          <h3 className="text-xs font-semibold text-primary-400 uppercase tracking-wider mb-2">
            Data Leakage Audit & Deduplication
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-center">
            <div className="p-2 rounded bg-surface-800/40">
              <p className="text-lg font-bold text-ink-100">{audit.exact_cross_split_groups}</p>
              <p className="text-[10px] text-ink-500">Cross-Split Dupes</p>
            </div>
            <div className="p-2 rounded bg-surface-800/40">
              <p className="text-lg font-bold font-mono text-amber-400">{audit.train_side_excluded_count}</p>
              <p className="text-[10px] text-ink-500">Excluded (Train Copy)</p>
            </div>
            <div className="p-2 rounded bg-surface-800/40">
              <p className="text-lg font-bold text-emerald-400">278</p>
              <p className="text-[10px] text-ink-500">Test Set (Untouched)</p>
            </div>
            <div className="p-2 rounded bg-surface-800/40">
              <p className="text-lg font-bold text-primary-400">100%</p>
              <p className="text-[10px] text-ink-500">Split Isolation</p>
            </div>
          </div>
        </div>
      )}

      {/* Experiments side-by-side comparison */}
      {hasMetrics && (expA || expB) && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Exp A */}
          <section className="glass-card rounded-xl p-5" aria-label="Exp A metrics">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-xs font-semibold text-ink-300 uppercase tracking-wider">
                Exp A: Standard Loss
              </h3>
              <span className="text-[10px] text-ink-500 font-mono">Unweighted</span>
            </div>
            {expA ? (
              <>
                <MetricRow label="Validation Accuracy" value={expA.val_accuracy} />
                <MetricRow label="Balanced Accuracy" value={expA.val_balanced_accuracy} />
                <MetricRow label="Macro F1-Score" value={expA.val_macro_f1} highlight />
                <MetricRow label="AUC-ROC" value={expA.val_auc_roc} />
                <MetricRow label="Best Epoch" value={expA.best_epoch} />
              </>
            ) : (
              <p className="text-xs text-ink-500">Exp A results unavailable.</p>
            )}
          </section>

          {/* Exp B */}
          <section className="glass-card rounded-xl p-5 border border-primary-500/30" aria-label="Exp B metrics">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-xs font-semibold text-primary-400 uppercase tracking-wider">
                Exp B: Weighted Loss (Recommended)
              </h3>
              <span className="text-[10px] text-primary-400 font-mono font-semibold">Weighted</span>
            </div>
            {expB ? (
              <>
                <MetricRow label="Validation Accuracy" value={expB.val_accuracy} />
                <MetricRow label="Balanced Accuracy" value={expB.val_balanced_accuracy} />
                <MetricRow label="Macro F1-Score" value={expB.val_macro_f1} highlight />
                <MetricRow label="AUC-ROC" value={expB.val_auc_roc} />
                <MetricRow label="Best Epoch" value={expB.best_epoch} />
              </>
            ) : (
              <p className="text-xs text-ink-500">Exp B results unavailable.</p>
            )}
          </section>
        </div>
      )}

      {/* Final test set performance */}
      {testRes && (
        <section className="glass-card rounded-xl p-5" aria-label="Final test evaluation">
          <h3 className="text-xs font-semibold text-ink-300 uppercase tracking-wider mb-4">
            Final Held-Out Test Set Performance (278 Images)
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="p-3 rounded-lg bg-surface-800/60 border border-surface-700/60">
              <p className="text-[10px] text-ink-500 uppercase">Test Accuracy</p>
              <p className="text-xl font-mono font-bold text-ink-100">{testRes.accuracy ? (testRes.accuracy * 100).toFixed(1) + '%' : 'N/A'}</p>
            </div>
            <div className="p-3 rounded-lg bg-surface-800/60 border border-surface-700/60">
              <p className="text-[10px] text-ink-500 uppercase">Balanced Acc</p>
              <p className="text-xl font-mono font-bold text-ink-100">{testRes.balanced_accuracy ? (testRes.balanced_accuracy * 100).toFixed(1) + '%' : 'N/A'}</p>
            </div>
            <div className="p-3 rounded-lg bg-surface-800/60 border border-surface-700/60">
              <p className="text-[10px] text-ink-500 uppercase">Macro F1</p>
              <p className="text-xl font-mono font-bold text-primary-400">{testRes.f1_macro ? testRes.f1_macro.toFixed(4) : 'N/A'}</p>
            </div>
            <div className="p-3 rounded-lg bg-surface-800/60 border border-surface-700/60">
              <p className="text-[10px] text-ink-500 uppercase">AUC-ROC</p>
              <p className="text-xl font-mono font-bold text-emerald-400">{testRes.auc_roc ? testRes.auc_roc.toFixed(4) : 'N/A'}</p>
            </div>
          </div>
        </section>
      )}

      {/* Phase 6 held-out model evaluation */}
      {hasMetrics && (binaryEval || multiclassEval || ftirEval) && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {(deployedBinary || binaryEval) && (
            <section className="glass-card rounded-xl p-5" aria-label="Binary evaluation metrics">
              <h3 className="text-xs font-semibold text-primary-400 uppercase tracking-wider mb-3">
                Binary Classifier ({binaryBenchmark?.test_images || binaryEval?.test_images} images)
              </h3>
              <MetricRow
                label="Test Accuracy"
                value={deployedBinary ? deployedBinary.test_metrics.accuracy : binaryEval.accuracy}
                highlight
              />
              <MetricRow
                label="Balanced Accuracy"
                value={
                  deployedBinary
                    ? deployedBinary.test_metrics.balanced_accuracy
                    : binaryEval.balanced_accuracy
                }
              />
              <MetricRow
                label="Macro F1-Score"
                value={deployedBinary ? deployedBinary.test_metrics.f1_macro : binaryEval.f1_macro}
              />
              <MetricRow
                label="AUC-ROC"
                value={deployedBinary ? deployedBinary.test_metrics.auc_roc : binaryEval.auc_roc}
              />
            </section>
          )}
          {multiclassEval && (
            <section className="glass-card rounded-xl p-5" aria-label="Multiclass evaluation metrics">
              <h3 className="text-xs font-semibold text-primary-400 uppercase tracking-wider mb-3">
                19-Class Classifier ({multiclassEval.test_images} images)
              </h3>
              <MetricRow label="Top-1 Accuracy" value={multiclassEval.accuracy} />
              <MetricRow label="Top-5 Accuracy" value={multiclassEval.top5_accuracy} highlight />
              <MetricRow label="Balanced Accuracy" value={multiclassEval.balanced_accuracy} />
              <MetricRow label="Macro F1-Score" value={multiclassEval.f1_macro} />
            </section>
          )}
          {ftirEval && (
            <section className="glass-card rounded-xl p-5" aria-label="FTIR evaluation metrics">
              <h3 className="text-xs font-semibold text-primary-400 uppercase tracking-wider mb-3">
                ATR-FTIR Classifier ({ftirEval.test_spectra} spectra)
              </h3>
              <MetricRow label="Test Accuracy" value={ftirEval.accuracy} highlight />
              <MetricRow label="Macro F1-Score" value={ftirEval.f1_macro} />
              <MetricRow label="AUC-ROC" value={ftirEval.auc_roc} />
              <MetricRow label="Conc. MAE (%)" value={ftirEval.concentration_regression?.mae_percent} />
            </section>
          )}
        </div>
      )}

      {/* Binary Architecture Benchmark Table */}
      {binaryBenchmark?.candidates?.length > 0 && (
        <section className="glass-card rounded-xl p-6 space-y-4" aria-label="Binary architecture benchmark">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-ink-200 uppercase tracking-wider">
                Binary Architecture Benchmark (Leak-Free Dataset I)
              </h3>
              <p className="text-xs text-ink-500 mt-1">
                Trained on {binaryBenchmark.train_images} images, selected strictly on {binaryBenchmark.val_images} validation images, and evaluated on {binaryBenchmark.test_images} held-out test images.
              </p>
            </div>
            <span className="text-[11px] font-mono px-2.5 py-1 rounded-md bg-olive-950/60 text-olive-400 border border-olive-700/40 shrink-0">
              Deployed: {binaryBenchmark.winner_label}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-surface-700 text-ink-400">
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 px-2 font-medium text-right">Test Acc</th>
                  <th className="py-2 px-2 font-medium text-right">Bal Acc</th>
                  <th className="py-2 px-2 font-medium text-right">Macro F1</th>
                  <th className="py-2 px-2 font-medium text-right">AUC-ROC</th>
                  <th className="py-2 px-2 font-medium text-right">Size</th>
                  <th className="py-2 pl-2 font-medium text-right">CPU Latency</th>
                </tr>
              </thead>
              <tbody>
                {binaryBenchmark.candidates.map((cand) => {
                  const isWinner = cand.id === binaryBenchmark.winner_id
                  const tm = cand.test_metrics || {}
                  return (
                    <tr
                      key={cand.id}
                      className={`border-b border-surface-800/80 last:border-0 ${
                        isWinner ? 'bg-olive-950/25 text-ink-100' : 'text-ink-300'
                      }`}
                    >
                      <td className="py-2.5 pr-3 font-medium">
                        <span>{cand.label}</span>
                        {isWinner && (
                          <span className="ml-2 text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-olive-900/60 text-olive-300 border border-olive-700/40">
                            Winner
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono">{(tm.accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-2 text-right font-mono">{(tm.balanced_accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-2 text-right font-mono font-semibold text-primary-400">
                        {tm.f1_macro.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono">{tm.auc_roc.toFixed(4)}</td>
                      <td className="py-2.5 px-2 text-right font-mono">{cand.size_mb.toFixed(1)} MB</td>
                      <td className="py-2.5 pl-2 text-right font-mono">{cand.latency_cpu?.mean_ms.toFixed(1)} ms</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Grad-CAM Visual Explanations Gallery */}
      {gradcamExamples.length > 0 && (
        <section className="glass-card rounded-xl p-6 space-y-4" aria-label="Grad-CAM visual explanations">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-ink-200 uppercase tracking-wider">
                Grad-CAM Visual Explanations
              </h3>
              <p className="text-xs text-ink-500 mt-1">
                Held-out ResNet18 attention maps highlighting regions that influenced predictions. Live Grad-CAM overlays are also generated for every uploaded image on the Detection page.
              </p>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              {[
                { id: 'all', label: 'All' },
                { id: 'binary', label: 'Binary' },
                { id: 'multiclass', label: '19-Class' },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setGradcamFilter(tab.id)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                    gradcamFilter === tab.id
                      ? 'bg-primary-500/20 text-primary-400 border border-primary-500/40'
                      : 'bg-surface-800 text-ink-400 border border-surface-700 hover:text-ink-200'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {filteredGradcam.map((item) => (
              <div key={item.name} className="rounded-lg bg-surface-900/70 border border-surface-700/60 p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-ink-200">{item.label}</span>
                  <span className="font-mono text-[10px] uppercase px-2 py-0.5 rounded bg-surface-800 text-ink-400 border border-surface-700">
                    {item.mode}
                  </span>
                </div>
                <img
                  src={item.url}
                  alt={item.label}
                  loading="lazy"
                  className="w-full rounded border border-surface-800 bg-white"
                />
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="text-center">
        <Link to="/detect" id="perf-to-detect" className="btn-primary text-xs">
          Test Live Image Detection
        </Link>
      </div>
    </div>
  )
}
