'use client';

import {useMemo, useState} from 'react';
import type {Architecture} from '@/lib/contract';
import type {SceneLayout} from '@/lib/architecture-layout';
import ArchitectureScene from './ArchitectureScene';
import ActivationControls,{useActivationWalkthrough,type LayerEntry} from './ActivationWalkthrough';

export default function ModelExplorer({architecture, overview, alternateModels, selected, onSelect, realActivations=false, activationEntry, controlsVisible=true, keyboardEnabled=true}: {
 architecture: Architecture;
 overview?: {model: Architecture; layout: SceneLayout};
 alternateModels?: readonly Architecture[];
 selected: string;
 onSelect: (id: string) => void;
 realActivations?: boolean;
 activationEntry?: LayerEntry;
 controlsVisible?: boolean;
 keyboardEnabled?: boolean;
}) {
 const activation=useActivationWalkthrough(architecture,realActivations,activationEntry,keyboardEnabled);
 const [detailsOpen,setDetailsOpen]=useState(false);
 const choices=overview?[overview.model,architecture,...(alternateModels??[])]:[architecture,...(alternateModels??[])];
 const [modelId,setModelId]=useState(choices[0].id);
 const model=choices.find(item=>item.id===modelId)??architecture;
 const sceneArchitecture=useMemo(()=>{
  if(!realActivations||!activation.ready||activation.unet)return model;
  const nodes=architecture.nodes.filter(n=>n.type==='conv'||n.type==='relu');
  return {...architecture,nodes,edges:nodes.slice(1).map((n,i)=>({from:nodes[i].id,to:n.id,kind:'flow' as const}))};
 },[architecture,model,realActivations,activation.ready,activation.unet]);
 const stage=sceneArchitecture.nodes.find(node=>node.id===selected)??sceneArchitecture.nodes[0];
 return <div className="workspace-model">
  <ArchitectureScene architecture={sceneArchitecture} layout={model===overview?.model?overview.layout:undefined} selected={alternateModels?stage.id:selected} activation={realActivations&&activation.ready?activation.scene:undefined} onSelect={id=>{if(realActivations&&activation.ready){const i=sceneArchitecture.nodes.findIndex(n=>n.id===id);activation.setStage(activation.unet?i:i+1);}else onSelect(id);}}/>
  {realActivations&&controlsVisible&&<ActivationControls control={activation} detailsOpen={detailsOpen} setDetailsOpen={setDetailsOpen}/>}
  {alternateModels&&controlsVisible&&<section className="notebook-architecture-inspector workspace-glass" aria-label="Final project architecture controls">
   {choices.length > 1&&<label className="notebook-stage">
    <span>Network</span>
    <select value={model.id} onChange={event=>{setModelId(event.target.value);onSelect('gray');}}>
     {choices.map(item=><option key={item.id} value={item.id}>{overview&&item===architecture?'ResNeXt-50 U-Net generator':item.name}</option>)}
    </select>
   </label>}
   <label className="notebook-stage">
    <span>Stage</span>
    <select value={stage.id} onChange={event=>onSelect(event.target.value)}>
     {model.nodes.map((node,index)=><option key={node.id} value={node.id}>{index+1}. {node.label}</option>)}
    </select>
    <output>{stage.shape.join(' × ')}</output>
   </label>
   <p className="notebook-stage-description">{stage.description}</p>
  </section>}
 </div>;
}
