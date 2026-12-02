'use client';
import {useState, type ReactNode} from 'react';
import {ChevronDown} from 'lucide-react';
import type {Run} from '@/lib/contract';

type Comparison = Pick<Run['samples'][number], 'id'|'input'|'prediction'|'target'>;

export function PreviewComparison({sample, predictionLabel = 'Model prediction', action}: {
 sample: Comparison; predictionLabel?: string; action?: ReactNode;
}) {
 const [wipe,setWipe]=useState(false),[position,setPosition]=useState(50);
 const pictures=[['Grayscale input',sample.input],[predictionLabel,sample.prediction],['Original color reference',sample.target]];
 return <>
  <div className="preview-triptych">
   {pictures.map(([label,url])=><figure key={label}>
    <figcaption>{label}</figcaption>
    <div className="preview-image">
     <img src={url} alt={`${sample.id}: ${label}`} loading="lazy"/>
    </div>
   </figure>)}
  </div>
  <div className="preview-controls">{action}<button type="button" aria-expanded={wipe} onClick={()=>setWipe(v=>!v)}>{wipe?'Hide':'Show'} prediction / reference slider</button><small>All three images use the same view area.</small></div>
  {wipe&&<div className="preview-wipe"><div className="preview-wipe-images"><img src={sample.target} alt={`${sample.id}: original color reference`}/><img className="preview-wipe-prediction" style={{clipPath:`inset(0 ${100-position}% 0 0)`}} src={sample.prediction} alt={`${sample.id}: model prediction, revealed on the left`}/><div className="preview-wipe-line" style={{left:`${position}%`}}/><div className="preview-wipe-labels"><span>Prediction</span><span>Original reference</span></div></div><label>Prediction reveal <output>{position}%</output><input aria-label="Prediction reveal percentage" aria-valuetext={`${position}% prediction revealed from the left`} type="range" min="0" max="100" value={position} onChange={e=>setPosition(Number(e.target.value))}/></label><small>Drag the slider or use arrow keys to compare aligned pixels.</small></div>}
 </>;
}

export default function PreviewGallery({run, checkpoint, onLayers}:{
 run?:Run; checkpoint:string; onLayers?:(sample:string,checkpoint:string)=>void;
}){
 const [selectedPairId,setSelectedPairId]=useState('');
 const samples=run?.samples||[];
 const group=samples.filter(s=>s.checkpoint===checkpoint),sample=group.find(s=>(s.provenance?.sourcePairId||s.id)===selectedPairId)||group[0];
 if(!sample)return <p className="compact-empty">No saved previews yet.</p>;
 return <section className="preview-gallery" aria-label="Checkpoint image comparisons">
  <div className="preview-thumbnails" aria-label="Preview examples">{group.map((s,i)=><button type="button" key={s.id} aria-pressed={s.id===sample.id} onClick={()=>setSelectedPairId(s.provenance?.sourcePairId||s.id)} title={s.id}><img src={s.target} alt="" loading="lazy"/><span>Example {i + 1}</span></button>)}</div>
  <p className="preview-caption">Example {group.indexOf(sample) + 1} of {group.length} · {sample.split} split{sample.provenance ? ` · step ${sample.provenance.step.toLocaleString()}` : ''}</p>
  <PreviewComparison sample={sample} action={onLayers&&<button type="button" onClick={()=>onLayers(sample.provenance?.sourcePairId||sample.id,checkpoint)}>Follow this example in main view</button>}/>
  <details className="run-details preview-details">
   <summary>Example details <ChevronDown size={14}/></summary>
   <dl>
    <div><dt>Example ID</dt><dd>{sample.id}</dd></div>
    {sample.provenance&&<>
     <div><dt>Source pair</dt><dd>{sample.provenance.sourcePairId}</dd></div>
     <div><dt>Selection seed</dt><dd>{sample.provenance.selectionSeed}</dd></div>
     <div><dt>Split version</dt><dd>{sample.provenance.splitVersion}</dd></div>
    </>}
    <div><dt>Dataset</dt><dd>{sample.datasetVersion}</dd></div>
    <div><dt>Checkpoint</dt><dd>{sample.checkpoint}</dd></div>
    {run?.source&&<div><dt>Source</dt><dd>{run.source}</dd></div>}
    {sample.notes&&<div><dt>Notes</dt><dd>{sample.notes}</dd></div>}
   </dl>
  </details>
 </section>;
}
