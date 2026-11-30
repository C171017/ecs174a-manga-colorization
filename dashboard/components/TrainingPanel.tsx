'use client';

import {useEffect, useRef, useState} from 'react';
import {ChevronDown, Clock, Cpu} from 'lucide-react';
import type {Run} from '@/lib/contract';

const format = (value: number | null | undefined) => value == null ? '—' : value.toPrecision(5);
const compact = Intl.NumberFormat('en', {notation:'compact', maximumFractionDigits: 1});
const count = Intl.NumberFormat('en');
const styles = [{key:'train', color:'#222', dash:undefined}, {key:'validation', color:'#666', dash:'5 4'}] as const;
const durationLabel = (seconds: number) => {
 const mins = Math.floor(seconds / 60);
 if (!mins) return `${Math.round(seconds)}s`;
 return mins >= 60 ? `${Math.floor(mins / 60)}h ${mins % 60}m` : `${mins}m ${Math.floor(seconds % 60)}s`;
};

function hasCompletedEpochHistory(run: Run | undefined, epochAveraged: boolean) {
 if (!run || !epochAveraged) return false;
 const {completed_epochs, epochs, optimizer_steps} = run.hyperparameters;
 const completed = completed_epochs ?? (run.status === 'completed' ? epochs : undefined);
 // Archived runs store one ordered point per completed epoch, starting at epoch 1.
 return run.history.length > 0 && run.history.length === completed &&
  run.history.at(-1)?.step === optimizer_steps;
}

function LossChart({history, labels, byEpoch, showEpochs}: {
 history: Run['history'];
 labels: string[];
 byEpoch: boolean;
 showEpochs: boolean;
}) {
 const plot = useRef<HTMLDivElement>(null);
 const [width, setWidth] = useState(640);
 const [active, setActive] = useState<number | null>(null);
 useEffect(() => {
  const observer = new ResizeObserver(([entry]) => setWidth(Math.max(200, entry.contentRect.width)));
  if (plot.current) observer.observe(plot.current);
  return () => observer.disconnect();
 }, []);
 const plotHeight = width < 420 ? 188 : 224;
 const height = plotHeight + (showEpochs ? 20 : 0);
 const left = 47, right = width - 18, top = 13, bottom = plotHeight - 32;
 const peak = history.reduce((value, d) => Math.max(value, d.train ?? 0, d.validation ?? 0), 0);
 const stepPower = 10 ** Math.floor(Math.log10(peak ? peak / 3 : 0.01));
 const stepSize = ( [1, 2, 2.5, 5, 10].find(multiplier => multiplier * stepPower * 3 >= peak) ?? 10 ) * stepPower;
 const max = stepSize * 3;
 const xmax = Math.max(1, history.at(-1)!.step);
 const x = (step: number) => left + step / xmax * (right - left);
 const y = (value: number) => bottom - value / max * (bottom - top);
 const point = active == null ? undefined : history[active];
 const epochTicks: {epoch: number; step: number}[] = [];
 if (showEpochs) {
  let previous = -Infinity;
  history.forEach(({step}, index) => {
   const position = x(step);
   if (index === history.length - 1 || (position - previous >= 32 && right - position >= 46)) {
    epochTicks.push({epoch: index + 1, step});
    previous = position;
   }
  });
 }
 const nearest = (position: number) => {
  let lo = 0, hi = history.length - 1;
  while (lo < hi) {
   const mid = (lo + hi) >>> 1;
   if (position > (x(history[mid].step) + x(history[mid + 1].step)) / 2) lo = mid + 1;
   else hi = mid;
  }
  return lo;
 };
 return <div className="loss-chart">
  <div className="loss-legend">
   {styles.map((s, i) => <span key={s.key}><i className={s.key}/>{labels[i]}</span>)}
   <small>{count.format(history.length)} {byEpoch || showEpochs ? 'recorded epochs' : 'recorded points'}</small>
  </div>
  <div className="loss-plot" ref={plot}>
   <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height} role="img" tabIndex={0}
    aria-label={`Training and validation loss by ${byEpoch ? 'epoch' : showEpochs ? 'epoch and optimizer step' : 'optimizer step'}. Use the arrow keys to inspect recorded points.`}
    onBlur={() => setActive(null)}
    onKeyDown={e => {
     if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
     e.preventDefault();
     setActive(i => i == null ? (e.key === 'ArrowRight' ? 0 : history.length - 1) :
      Math.max(0, Math.min(history.length - 1, i + (e.key === 'ArrowRight' ? 1 : -1))));
    }}
    onPointerLeave={() => setActive(null)}
    onPointerMove={e => {
     const {left: start, width: actual} = e.currentTarget.getBoundingClientRect();
     const pos = (e.clientX - start) / actual * width;
     setActive(pos < left - 4 || pos > right + 4 ? null : nearest(pos));
    }}>
    {[0, 1/3, 2/3, 1].map(t => <g key={t}>
     <line x1={left} x2={right} y1={y(max * t)} y2={y(max * t)} stroke="#00000026"/>
     <text x={left - 8} y={y(max * t) + 4} textAnchor="end">{t ? (max * t).toPrecision(2) : '0'}</text>
    </g>)}
    {showEpochs && <g aria-hidden="true">
     <text x={left - 8} y={bottom + 19} textAnchor="end">Epoch</text>
     {epochTicks.map(({epoch, step}) => <text key={epoch} x={x(step)} y={bottom + 19}
      textAnchor={epoch===history.length?'end':'middle'}>{count.format(epoch)}</text>)}
    </g>}
    {(xmax < 4 ? [0, xmax] : [0, Math.round(xmax / 2), xmax]).map(step => <text key={step} x={x(step)}
     y={bottom + (showEpochs ? 39 : 19)} textAnchor={step===xmax?'end':'middle'}>{compact.format(step)}</text>)}
    {styles.map(s => {
     let continuing = false;
     const path = history.map(p => {
      const v = p[s.key];
      if (v == null) {continuing = false; return '';}
      const segment = `${continuing ? 'L' : 'M'}${x(p.step)},${y(v)}`;
      continuing = true;
      return segment;
     }).join(' ');
     return <g key={s.key}>
      <path d={path} fill="none" stroke={s.color} strokeWidth={2.2} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round"/>
      {history.map((p,i) => p[s.key] != null && (i === history.length - 1 || (history[i - 1]?.[s.key] == null && history[i + 1]?.[s.key] == null)) &&
       <circle key={p.step} cx={x(p.step)} cy={y(p[s.key]!)} r={3} fill={s.color}/>)}
     </g>;
    })}
    {point && <g aria-hidden="true">
     <line x1={x(point.step)} x2={x(point.step)} y1={top} y2={bottom} stroke="#888" strokeDasharray="3 3"/>
     {styles.map(s => point[s.key] != null && <circle key={s.key} cx={x(point.step)} cy={y(point[s.key]!)} r={4} stroke="white" strokeWidth={1.5} fill={s.color}/>)}
    </g>}
   </svg>
   {point && <div className="loss-tip" role="status" style={{left: Math.max(0, Math.min(width - 177, x(point.step) + (x(point.step) > width / 2 ? -183 : 8)))}}>
    <strong>{showEpochs && active != null && `Epoch ${count.format(active + 1)} · `}
     {byEpoch ? 'Epoch' : 'Step'} {count.format(point.step)}</strong>
    {styles.map((s,i) => <span key={s.key}>{labels[i]} <b>{format(point[s.key])}</b></span>)}
   </div>}
  </div>
  <p className="loss-axis">{byEpoch ? 'Epoch' : 'Optimizer step'}</p>
 </div>;
}

export default function TrainingPanel({run, objective}: {run?: Run; objective?: string | null}) {
 const history = run?.history ?? [];
 const last = history.at(-1);
 const loss = String(run?.hyperparameters?.loss || objective || '').toLowerCase();
 const labels = /cross[- _]entropy/.test(loss) ? ['Training cross-entropy', 'Validation cross-entropy'] : [
  loss === 'chroma-weighted-l1' ? 'Training chroma-weighted L1' :
   /\bl1\b|absolute/.test(loss) ? 'Training L1' : /mse|squared/.test(loss) ? 'Training MSE' : 'Training loss',
  /validation MAE/i.test(run?.notes || '') ? 'Validation MAE' : /mse|squared/.test(loss) ? 'Validation MSE' : 'Validation loss',
 ];
 const byEpoch = run?.hyperparameters?.history_axis === 'epoch';
 const epochAveraged = /\bepoch-averaged?\b/i.test(run?.notes ?? '');
 const showEpochs = !byEpoch && hasCompletedEpochHistory(run, epochAveraged);
 const lastLocation = last && [
  showEpochs && `epoch ${count.format(history.length)}`,
  `${byEpoch ? 'epoch' : 'step'} ${count.format(last.step)}`,
 ].filter(Boolean).join(' · ');

 return <div className="lab-training">
  <div className="lab-loss">
   <div className="lab-panel-heading"><h3>Loss over training</h3>{objective && <p>{objective}</p>}</div>
   {history.length ? <LossChart key={run?.id} history={history} labels={labels} byEpoch={byEpoch} showEpochs={showEpochs}/> :
    <p className="compact-empty">{run ? 'No loss history in this snapshot. Check Results for saved metrics or previews.' : 'No training runs yet.'}</p>}
   {epochAveraged && <p className="loss-note">Each point represents a completed epoch. Batch losses are omitted.</p>}
   {run?.notes?.includes('rounded to seven decimal places') && <p className="loss-note">Historical values were rounded to seven decimal places.</p>}
  </div>
  {run && <aside className="lab-run-summary" aria-label="Run summary">
   <div className="lab-panel-heading"><h3>Run summary</h3>
    <p>{lastLocation ? `Last recorded values · ${lastLocation}` : run.source?.toLowerCase().includes('archiv') ? 'Archived GPU result' : 'Saved run snapshot'}</p>
   </div>
   {last && <div className="loss-values">{styles.map((s,i) => <div key={s.key}>
    <span><i className={s.key}/>{labels[i]}</span><strong>{format(last[s.key])}</strong>
   </div>)}</div>}
   <dl className="run-facts">
    {run.durationSeconds != null && <div><dt><Clock size={15}/>Duration</dt><dd title={`${run.durationSeconds.toLocaleString()} seconds`}>{durationLabel(run.durationSeconds)}</dd></div>}
    {run.hardware && <div><dt><Cpu size={15}/>Hardware</dt><dd>{run.hardware}</dd></div>}
   </dl>
   <details className="run-details"><summary>Dataset &amp; run details <ChevronDown size={14}/></summary><dl>
    <div><dt>Dataset version</dt><dd>{run.datasetVersion || 'Not set'}</dd></div>
    <div><dt>Split version</dt><dd>{run.splitVersion || 'Not set'}</dd></div>
    <div><dt>Cost</dt><dd>{run.cost ? `${run.cost.amount} ${run.cost.currency} · ${run.cost.basis}` : 'Not set'}</dd></div>
    {run.durationSeconds != null && <div><dt>Exact duration</dt><dd>{run.durationSeconds.toLocaleString()} seconds</dd></div>}
   </dl></details>
  </aside>}
 </div>;
}
