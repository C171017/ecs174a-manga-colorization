'use client';

import {useState} from 'react';
import {ChevronDown} from 'lucide-react';
import {PreviewComparison} from './PreviewGallery';
import {
 finalProjectArchitecture, finalProjectFiles, finalProjectMetrics, finalProjectNotebook,
} from '@/lib/final-project';
import pages from '@/lib/final-project-pages.json';
import checkpoints from '@/lib/final-project-checkpoints.json';

const assets = '/final-project';
const sources = {
 v2: 'Pretrained V2',
 experiments: 'Experiments 1–7',
 notebook: 'Saved notebook output',
} as const;
type Source = keyof typeof sources;

export function FinalProjectResults() {
 const [source, setSource] = useState<Source>('v2');
 const [comparisonPage, setComparisonPage] = useState(pages.v2[0]);
 const [notebookPage, setNotebookPage] = useState(pages.notebook[0]);
 const [experiment, setExperiment] = useState('7');
 const notebook = source === 'notebook';
 const page = notebook ? notebookPage : comparisonPage;
 const pageLabel = notebook ? 'Example' : 'Page';
 const id = `${pageLabel} ${page}`;
 const folder = `${assets}/${source}/${page}`;
 const prediction = source === 'experiments' ? `experiment-${experiment}` : 'prediction';
 const predictionLabel = notebook ? 'Experiment 6 prediction' : source === 'experiments'
  ? `Experiment ${experiment} prediction` : 'Pretrained V2 prediction';

 return <div className="results-panel final-project-panel">
  <section aria-label="Notebook test metrics">
   <h3>Notebook test results</h3>
   <div className="metric-grid">
    {finalProjectMetrics.map(metric => <div className="metric" key={metric.name}>
     <span>{metric.name}</span>
     <strong>{'unit' in metric ? `${metric.value.toFixed(2)}${metric.unit}` : metric.value.toPrecision(5)}</strong>
     <small>{metric.definition}</small>
    </div>)}
   </div>
   <p className="subtle-note">The saved evaluation uses the notebook’s 80/10/10 split with seed 42. The dataset revision and evaluated checkpoint are unverified.</p>
  </section>
  <section className="preview-gallery" aria-label="Final project comparisons">
   <div className="preview-heading final-project-preview-controls">
    <label>Preview source
     <select value={source} onChange={event=>setSource(event.target.value as Source)}>
      {Object.entries(sources).map(([value,label])=><option key={value} value={value}>{label}</option>)}
     </select>
    </label>
    {source==='experiments'&&<label>Experiment
     <select value={experiment} onChange={event=>setExperiment(event.target.value)}>
      {Array.from({length:7},(_,index)=><option key={index+1} value={index+1}>Experiment {index+1}</option>)}
     </select>
    </label>}
   </div>
   <div className="preview-thumbnails" aria-label="Comparison pages">
    {(notebook ? pages.notebook : pages.v2).map(number=><button key={number} type="button"
     aria-pressed={number===page} onClick={()=>notebook ? setNotebookPage(number) : setComparisonPage(number)}>
     <img src={`${assets}/${source}/${number}/input.webp`} alt="" loading="lazy"/>
     <span>{pageLabel} {number}</span>
    </button>)}
   </div>
   {notebook&&<p className="preview-caption">The saved output labels these images Experiment 6. The notebook code currently references Experiment 8.</p>}
   <PreviewComparison predictionLabel={predictionLabel} sample={{
    id, input: folder + '/input.webp', prediction: `${folder}/${prediction}.webp`, target: folder + '/reference.webp',
   }}/>
   <details className="run-details preview-details">
    <summary>Original files <ChevronDown size={14}/></summary>
    <ul className="final-project-links">
     <li><a href={finalProjectNotebook} target="_blank" rel="noreferrer">Training notebook</a></li>
     <li><a href={finalProjectFiles + '/all_experiments_comparison.png'} target="_blank" rel="noreferrer">Experiments 1–5 sheet</a></li>
     <li><a href={finalProjectFiles + '/all_7_experiments_comparison.png'} target="_blank" rel="noreferrer">Experiments 1–7 sheet</a></li>
     <li><a href={finalProjectFiles + '/Pretrained_V2/V2_comparison.png'} target="_blank" rel="noreferrer">Pretrained V2 sheet</a></li>
     {source==='v2'&&<li><a href={`${finalProjectFiles}/Pretrained_V2/image_${page}.png`} target="_blank" rel="noreferrer">Original V2 prediction for page {page}</a></li>}
    </ul>
   </details>
  </section>
 </div>;
}

export function FinalProjectTraining() {
 return <div className="final-project-panel">
  <h3>Saved training plots</h3>
  <p className="subtle-note">The notebook training cell records an interruption. The figures are the saved outputs, and their originating checkpoint is unverified.</p>
  <div className="final-project-plots">
   <a href={assets + '/gan-loss.png'} target="_blank" rel="noreferrer">
    <img src={assets + '/gan-loss.png'} alt="Saved generator and discriminator loss by epoch" width={686} height={470}/>
   </a>
   <a href={assets + '/pixel-loss.png'} target="_blank" rel="noreferrer">
    <img src={assets + '/pixel-loss.png'} alt="Saved training and validation pixel L1 loss by epoch" width={708} height={470}/>
   </a>
  </div>
 </div>;
}

export function FinalProjectConfiguration() {
 const settings = [
  ['Generator', 'ResNeXt-50 32×4d ImageNet encoder, U-Net decoder, sigmoid RGB output'],
  ['Discriminator', 'Conditional PatchGAN, 70 × 70 receptive field'],
  ['Generator objective', finalProjectArchitecture.loss],
  ['Optimizer', 'Adam with betas (0.5, 0.999)'],
  ['Learning rates', 'Encoder 2e-5 · decoder 2e-4 · discriminator 5e-5'],
  ['Notebook data setup', '1,024 × 1,024 pages · batch size 1 · 80/10/10 split · seed 42'],
  ['Resume files', 'gan_generator_exp8.pth and gan_discriminator_exp8.pth'],
 ];
 return <div className="final-project-panel">
  <h3>Configuration in the notebook</h3>
  <dl className="run-facts final-project-config">
   {settings.map(([name,value])=><div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
  </dl>
  <details className="run-details final-project-checkpoints">
   <summary>{checkpoints.length} verified checkpoint archives <ChevronDown size={14}/></summary>
   <ul className="final-project-links">
    {checkpoints.map(checkpoint=><li key={checkpoint.file}>
     <strong>{checkpoint.file}</strong> · {checkpoint.model} · {(checkpoint.bytes / 1024**2).toFixed(1)} MiB
     <br/><small title={checkpoint.sha256}>SHA-256 {checkpoint.sha256.slice(0,12)}</small>
    </li>)}
   </ul>
  </details>
  <a href={finalProjectNotebook} target="_blank" rel="noreferrer">Open the source notebook</a>
 </div>;
}

export function FinalProjectTrialConfiguration() {
 return <div className="final-project-panel">
  <h3>Proposed loss comparison</h3>
  <dl className="run-facts final-project-config">
   <div><dt>RGB L1</dt><dd>Three sigmoid RGB channels with pixelwise L1.</dd></div>
   <div><dt>Lab cross-entropy</dt><dd>64 logits per pixel, arranged as 8 bins on each chroma axis. Select the highest-scoring bin and use the input’s Lab lightness to reconstruct RGB.</dd></div>
   <div><dt>Shared setup</dt><dd>ImageNet-initialized ResNeXt-50 U-Net, 80/10/10 split, seed 42, Adam, four planned epochs.</dd></div>
   <div><dt>Status</dt><dd>Trial notebook prepared. Checkpoints, evaluation metrics, and previews are pending training.</dd></div>
  </dl>
 </div>;
}
