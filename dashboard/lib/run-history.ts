import type {Run, Saved} from './contract';

export function latestSavedRun(runs: Saved<Run>[] | undefined, architectureId: string) {
  return runs?.filter(run => run.architectureId === architectureId)
    .sort((a, b) => a._savedAt.localeCompare(b._savedAt)
      || a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id))
    .at(-1);
}

// Among the archived pages shared across the models, this reference has the widest
// combination of hue variety and light-to-dark range in the colored regions.
const representativeSource = 'data/train-00036-of-00043.parquet:1:70';

export function representativeColorization(run?: Run) {
  if (run?.status !== 'completed') return;
  return run.samples.find(sample =>
    sample.split === 'validation' && sample.datasetVersion === run.datasetVersion
    && sample.checkpoint === run.checkpoint
    && (sample.provenance
      ? sample.provenance.sourcePairId === representativeSource
      : sample.notes?.startsWith(`Original source ${representativeSource};`)
        || sample.notes?.startsWith(`Source pair: ${representativeSource};`))
  )?.prediction;
}

const unclippedRgbMaeDefinition = 'Recorded full-validation pixel-weighted RGB error over 1769 images; target range [0,1], predictions unclipped.';
const clippedRgbMaeDefinition = 'Pixel-weighted RGB absolute error after argmax chroma decoding and clipping to [0,1].';

function validationMae(run: Run, name = 'validation mae') {
  return run.metrics.find(metric =>
    metric.split === 'validation' && metric.name.trim().toLowerCase() === name
    && metric.datasetVersion === run.datasetVersion && metric.checkpoint === run.checkpoint
    && metric.value >= 0
  );
}

export function validationMaeChange(parent?: Run, child?: Run) {
  if (!parent || !child || parent.status !== 'completed' || child.status !== 'completed'
    || !parent.datasetVersion || parent.datasetVersion !== child.datasetVersion
    || !parent.splitVersion || parent.splitVersion !== child.splitVersion) return;

  const before = validationMae(parent);
  const after = validationMae(child) ?? validationMae(child, 'validation rgb mae');
  if (!before || !after) return;

  // For targets in [0,1], clipping can only lower MAE. A higher clipped
  // score therefore still establishes a regression against the baseline.
  const clippingDiffers = before.definition === unclippedRgbMaeDefinition
    && after.definition === clippedRgbMaeDefinition && after.value > before.value;
  if (before.definition !== after.definition && !clippingDiffers) return;

  const difference = after.value - before.value;
  const direction = difference === 0 ? 'unchanged' : difference < 0 ? 'lower' : 'higher';
  const percent = before.value === 0 ? null : 100 * (difference / before.value);
  return {before: before.value, after: after.value, direction, percent, clippingDiffers};
}
