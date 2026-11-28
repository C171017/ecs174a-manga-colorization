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

function validationMae(run: Run) {
  return run.metrics.find(metric =>
    metric.split === 'validation' && metric.name.trim().toLowerCase() === 'validation mae'
    && metric.datasetVersion === run.datasetVersion && metric.checkpoint === run.checkpoint
    && metric.value >= 0
  );
}

export function validationMaeChange(parent?: Run, child?: Run) {
  if (!parent || !child || parent.status !== 'completed' || child.status !== 'completed'
    || !parent.datasetVersion || parent.datasetVersion !== child.datasetVersion
    || !parent.splitVersion || parent.splitVersion !== child.splitVersion) return;

  const before = validationMae(parent);
  const after = validationMae(child);
  if (!before || !after || before.definition !== after.definition) return;

  const difference = after.value - before.value;
  const direction = difference === 0 ? 'unchanged' : difference < 0 ? 'lower' : 'higher';
  const percent = before.value === 0 ? null : 100 * (difference / before.value);
  return {before: before.value, after: after.value, direction, percent};
}
