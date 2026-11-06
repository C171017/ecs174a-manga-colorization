import data from './setting-priorities.json';

export type SettingPriority = {score:number;reason:string;when?:string};
export const priorityTiers = data.tiers;
export const priorityContext = data.context;
export const priorityScale = data.scale;
export const priorityConditions = data.conditionalNote;
const priorities:Record<string,SettingPriority> = data.settings;

export function priorityFor(key:string):SettingPriority {
  const priority=priorities[key];
  if(!priority) throw new Error(`No importance rating for setting: ${key}`);
  return priority;
}

export function tierFor(score:number) {
  const tier=priorityTiers.find(tier=>score>=tier.min&&score<=tier.max);
  if(!tier) throw new Error(`Importance score outside the 0–100 scale: ${score}`);
  return tier;
}

export function compareImportance(a:{key:string},b:{key:string}) {
  return priorityFor(b.key).score-priorityFor(a.key).score || a.key.localeCompare(b.key);
}
