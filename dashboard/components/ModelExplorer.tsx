'use client';

import {useMemo, useState} from 'react';
import {ArrowDownRight, ArrowRight, X} from 'lucide-react';
import {parameters, type Architecture, type Layer} from '@/lib/contract';
import ArchitectureScene from './ArchitectureScene';
import ActivationControls,{useActivationWalkthrough,type LayerEntry} from './ActivationWalkthrough';

const kind = (layer: Layer) => layer.type === 'other' && /relu/i.test(layer.label) ? 'relu' : layer.type;
const labels: Record<Layer['type'], string> = {
 input: 'Input', conv: 'Convolution', relu: 'Activation', output: 'Output',
 pool: 'Pooling', upsample: 'Upsampling', concat: 'Concatenation', add: 'Addition', other: 'Operation',
};
const displayKind = (layer: Layer) => layer.id === 'repeat' ? 'input' : layer.id === 'rgb' ? 'output' :
 layer.id === 'bridge' ? 'relu' : layer.id.startsWith('enc-') ? 'conv' :
 layer.id.startsWith('dec-') ? 'decoder' : kind(layer);
const stageLabel = (layer: Layer) => layer.id.startsWith('enc-') ? 'Encoder' :
 layer.id.startsWith('dec-') ? 'Decoder' : layer.id === 'repeat' ? 'Preprocessing' : labels[kind(layer)];

export default function ModelExplorer({architecture, selected, onSelect, open, onClose, realActivations=false, activationEntry, controlsVisible=true, keyboardEnabled=true}: {
 architecture: Architecture;
 selected: string;
 onSelect: (id: string) => void;
 open: boolean;
 onClose: () => void;
 realActivations?: boolean;
 activationEntry?: LayerEntry;
 controlsVisible?: boolean;
 keyboardEnabled?: boolean;
}) {
 const activation=useActivationWalkthrough(architecture,realActivations,activationEntry,keyboardEnabled);
 const [detailsOpen,setDetailsOpen]=useState(false);
 const sceneArchitecture=useMemo(()=>{
  if(!realActivations||!activation.ready||activation.unet)return architecture;
  const nodes=architecture.nodes.filter(n=>n.type==='conv'||n.type==='relu');
  return {...architecture,nodes,edges:nodes.slice(1).map((n,i)=>({from:nodes[i].id,to:n.id,kind:'flow' as const}))};
 },[architecture,realActivations,activation.ready,activation.unet]);
 const {nodes, edges} = architecture;
 const index = Math.max(0, nodes.findIndex(layer => layer.id === selected));
 const node = nodes[index];
 const count = parameters(node);
 const linear = edges.length === nodes.length - 1 && nodes.slice(1).every((n, i) =>
  edges.some(e => e.from === nodes[i].id && e.to === n.id && e.kind === 'flow'));
 const connections = [
  ...edges.filter(e => e.to === node.id),
  ...edges.filter(e => e.from === node.id),
 ];
 return <div className="workspace-model">
  <ArchitectureScene architecture={sceneArchitecture} selected={node.id} activation={realActivations&&activation.ready?activation.scene:undefined} onSelect={id=>{if(realActivations&&activation.ready){const i=sceneArchitecture.nodes.findIndex(n=>n.id===id);activation.setStage(activation.unet?i:i+1);}else onSelect(id);}}/>
  {realActivations&&controlsVisible&&<ActivationControls control={activation} detailsOpen={detailsOpen} setDetailsOpen={setDetailsOpen}/>}
  <section className="lab-card workspace-layers workspace-glass" id="lab-layers" aria-labelledby="lab-layers-title" hidden={!open}>
   <header className="model-panel-header">
    <h2 id="lab-layers-title">Layers</h2>
    <button className="model-panel-close" onClick={onClose} aria-label="Close Layers panel"><X size={16}/></button>
   </header>
   <aside className="model-inspector" aria-label="Layer inspector">
    <div className="model-inspector-main">
     <div className="model-inspector-title"><h3>{node.label}</h3><div className="model-inspector-meta"><span className="model-kind" data-kind={displayKind(node)}>{stageLabel(node)}</span><span>{linear ? 'Layer' : 'Stage'} {index + 1} of {nodes.length}</span></div></div>
     {node.description && <p className="model-description">{node.description}</p>}
     {connections.length > 0 && <div className="model-connections" role="group" aria-label="Layer connections">
      {connections.map((edge, i) => {
       const input = edge.to === node.id;
       const neighbor = nodes.find(n => n.id === (input ? edge.from : edge.to));
       return neighbor && <button key={i} onClick={() => onSelect(neighbor.id)}>
        {input ? <ArrowDownRight size={14}/> : <ArrowRight size={14}/>}
        <span>{input ? 'From' : 'To'} {neighbor.label}</span>
        {edge.kind === 'skip' && <small>Skip</small>}
       </button>;
      })}
     </div>}
    </div>
    <dl className="model-specs">
     <div><dt>Output shape</dt><dd>{node.shape.join(' × ')}</dd></div>
     <div><dt>{count.exact ? 'Parameters' : count.count ? 'Kernel weights' : 'Parameters'}</dt><dd>{!count.exact && !count.count ? 'Not recorded' : count.count.toLocaleString()}</dd></div>
     {node.type === 'conv' && <div><dt>Filters</dt><dd>{node.shape[2]}</dd></div>}
     {node.kernel != null && <div><dt>Filter size</dt><dd>{node.kernel} × {node.kernel}{node.inChannels != null && ` × ${node.inChannels}`}</dd></div>}
     {node.stride != null && <div><dt>Stride</dt><dd>{node.stride}</dd></div>}
     {node.padding != null && <div><dt>Padding</dt><dd>{node.padding} px</dd></div>}
     {node.type === 'conv' && <div><dt>Bias</dt><dd>{node.bias == null ? 'Not set' : node.bias ? 'Enabled' : 'Disabled'}</dd></div>}
    </dl>
   </aside>
 </section></div>;
}
