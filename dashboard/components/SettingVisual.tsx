import {architectureDataVisuals} from './setting-visuals/architecture-data';
import {optimizationRuntimeVisuals} from './setting-visuals/optimization-runtime';
import {lossEvaluationFutureVisuals} from './setting-visuals/loss-evaluation-future';

export const settingVisualGroups = [architectureDataVisuals, optimizationRuntimeVisuals, lossEvaluationFutureVisuals];
export const settingVisuals = Object.assign({}, ...settingVisualGroups);

export default function SettingVisual({settingKey}:{settingKey:string}) {
  const visual=settingVisuals[settingKey];
  if(!visual) throw new Error(`No conceptual diagram for setting: ${settingKey}`);
  return <svg className="setting-symbol" viewBox="0 0 224 96" width="224" height="96" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" role="img" aria-label={`Conceptual diagram: ${visual.description}`} data-setting-visual={settingKey}>
    <title>{`${visual.description} (conceptual illustration)`}</title>
    {visual.drawing}
  </svg>;
}
