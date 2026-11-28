'use client';

import {useMemo, useState} from 'react';
import type {Architecture} from '@/lib/contract';
import ArchitectureScene from './ArchitectureScene';
import ActivationControls,{useActivationWalkthrough,type LayerEntry} from './ActivationWalkthrough';

export default function ModelExplorer({architecture, selected, onSelect, realActivations=false, activationEntry, controlsVisible=true, keyboardEnabled=true}: {
 architecture: Architecture;
 selected: string;
 onSelect: (id: string) => void;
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
 return <div className="workspace-model">
  <ArchitectureScene architecture={sceneArchitecture} selected={selected} activation={realActivations&&activation.ready?activation.scene:undefined} onSelect={id=>{if(realActivations&&activation.ready){const i=sceneArchitecture.nodes.findIndex(n=>n.id===id);activation.setStage(activation.unet?i:i+1);}else onSelect(id);}}/>
  {realActivations&&controlsVisible&&<ActivationControls control={activation} detailsOpen={detailsOpen} setDetailsOpen={setDetailsOpen}/>}
 </div>;
}
