'use client';

import {useState} from 'react';
import {ChevronDown} from 'lucide-react';
import PreviewGallery from './PreviewGallery';
import type {Run} from '@/lib/contract';

export default function ResultsPanel({run, onLayers}: {
 run?: Run;
 onLayers?: (sample: string, checkpoint: string) => void;
}) {
 const [selection, setSelection] = useState('');
 const epochs = run?.checkpoints;
 const selected = run?.checkpoint;
 const labels = epochs
  ? epochs.map(({epoch, checkpoint}) => ({checkpoint, label: `Epoch ${epoch}${checkpoint === selected ? ' · best' : ''}`}))
  : [...new Set(run?.samples.map(sample => sample.checkpoint))].map((checkpoint, index) => ({
   checkpoint, label: `Checkpoint ${index + 1}${checkpoint === selected ? ' · run checkpoint' : ''}`,
  }));
 const checkpoint = labels.some(option => option.checkpoint === selection)
  ? selection : (epochs ? selected : labels.at(-1)?.checkpoint) ?? '';
 const metrics = run?.metrics.filter(metric => !epochs || metric.checkpoint === checkpoint) ?? [];

 return <div className="results-panel">
  {run?.notes?.startsWith('INTEGRATION TEST') && <p className="preview-qa" role="note">
   Synthetic QA only · this integration test is not a trained model result. {run.notes}
  </p>}
  {labels.length > 1 && <div className="preview-heading"><label>
   {epochs ? 'Epoch' : 'Checkpoint'}
   <select value={checkpoint} onChange={event => setSelection(event.target.value)}>
    {labels.map(option => <option key={option.checkpoint} value={option.checkpoint}>{option.label}</option>)}
   </select>
  </label></div>}
  {metrics.length > 0 && <section aria-label="Evaluation metrics"><div className="metric-grid">
   {metrics.map(metric => <div className="metric" key={`${metric.name}-${metric.split}`}>
    <span>{metric.name}{!metric.name.toLowerCase().split(/[^a-z]+/).includes(metric.split) && ` · ${metric.split}`}</span>
    <strong>{metric.value.toPrecision(5)}</strong><small>{metric.definition}</small>
    <details className="run-details"><summary>Metric details <ChevronDown size={14}/></summary><dl>
     <div><dt>Dataset</dt><dd>{metric.datasetVersion}</dd></div>
     <div><dt>Checkpoint</dt><dd>{metric.checkpoint}</dd></div>
    </dl></details>
   </div>)}
  </div></section>}
  <PreviewGallery run={run} checkpoint={checkpoint} onLayers={onLayers}/>
  {run && Number(run.hyperparameters.preview_requested) > Number(run.hyperparameters.preview_available) &&
   <p className="subtle-note" role="note">{Number(run.hyperparameters.preview_available)} of {Number(run.hyperparameters.preview_requested)} saved preview images are available. Missing images will be retried; the complete recorded loss history is included.</p>}
 </div>;
}
