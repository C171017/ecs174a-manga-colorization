import type {Run, Saved} from './contract';

export function latestSavedRun(runs: Saved<Run>[] | undefined, architectureId: string) {
  return runs?.filter(run => run.architectureId === architectureId)
    .sort((a, b) => a._savedAt.localeCompare(b._savedAt)
      || a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id))
    .at(-1);
}

// The original montage opens on this shared, high-color panel.
const featuredSource = 'data/train-00036-of-00043.parquet:1:70';
const previewShard = 'data/train-00036-of-00043.parquet:';
const previewDataset = 'MichaelP84/manga-colorization-dataset@a4f5be088cc1c47460f0bc07cafe8328e4ac8897';
// Percent centers measured from the printed area of the shared grayscale pages.
const artworkCenters: Record<string, number> = {
  '1:71': 50, '1:72': 51.1, '1:73': 44.8, '1:74': 55.25, '1:75': 44.8,
  '2:0': 55.25, '2:1': 55.25, '2:2': 44.8,
};

export function checkpointColorizations(run: Run) {
  const pages = new Map<string, {page: string; src: string; reference: string; featured: boolean; artworkCenter?: number}>();
  if (run.status !== 'completed') return [...pages.values()];
  for (const sample of run.samples) {
    if (sample.split !== 'validation' || sample.datasetVersion !== run.datasetVersion
        || sample.checkpoint !== run.checkpoint) continue;
    const source = sample.provenance?.sourcePairId
      ?? sample.notes?.match(/^(?:Original source |Source pair: )([^;]+);/)?.[1];
    // Without source identity, the image can only be shown for its own run.
    const page = JSON.stringify(source ? [sample.datasetVersion, source] : [run.id, sample.id, null]);
    const artworkCenter = sample.datasetVersion === previewDataset && source?.startsWith(previewShard)
      ? artworkCenters[source.slice(previewShard.length)] : undefined;
    if (!pages.has(page)) pages.set(page, {
      page, src: sample.prediction, reference: sample.target, featured: source === featuredSource, artworkCenter,
    });
    if (pages.size === 6) break;
  }
  return [...pages.values()];
}

const unclippedRgbMaeDefinition = 'Recorded full-validation pixel-weighted RGB error over 1769 images; target range [0,1], predictions unclipped.';
const unetRgbMaeDefinition = 'Mean absolute RGB error. Pixel-weighted RGB over 1,769 validation pages. Targets in [0,1]; predictions unclipped. BF16 forward, float32 error, float64 sums.';
const clippedRgbMaeDefinition = 'Pixel-weighted RGB absolute error after argmax chroma decoding and clipping to [0,1].';

function checkpointValidationMetric(run: Run, name: string) {
  return run.metrics.find(metric =>
    metric.split === 'validation' && metric.name.trim().toLowerCase() === name
    && metric.datasetVersion === run.datasetVersion && metric.checkpoint === run.checkpoint
    && metric.value >= 0
  );
}

export type BestEpochLoss = {
  value: number;
  label: string;
  shortLabel: string;
  epoch?: number;
  color?: string;
};

export function bestEpochLosses(runs: Run[]) {
  const losses = new Map<string, BestEpochLoss>();
  const comparable = new Map<string, BestEpochLoss[]>();

  for (const run of runs) {
    if (run.status !== 'completed') continue;
    const crossEntropy = checkpointValidationMetric(run, 'validation cross-entropy');
    const mae = checkpointValidationMetric(run, 'validation mae');
    const rgbMae = checkpointValidationMetric(run, 'validation rgb mae');
    const metric = (run.hyperparameters.loss === 'cross_entropy' ? crossEntropy : undefined)
      ?? mae ?? rgbMae ?? crossEntropy;
    if (!metric) continue;

    const isCrossEntropy = metric === crossEntropy;
    const isUnclipped = metric.definition === unclippedRgbMaeDefinition || metric.definition === unetRgbMaeDefinition;
    const epoch = run.hyperparameters.best_epoch;
    const loss = {
      value: metric.value,
      label: isCrossEntropy ? 'Validation cross-entropy'
        : metric.definition === clippedRgbMaeDefinition ? 'Validation RGB MAE (clipped)'
        : isUnclipped ? 'Validation RGB MAE' : 'Validation MAE',
      shortLabel: isCrossEntropy ? 'CE' : 'MAE',
      epoch: typeof epoch === 'number' && Number.isInteger(epoch) && epoch > 0 ? epoch : undefined,
    };
    losses.set(run.id, loss);
    if (!isCrossEntropy && isUnclipped && run.datasetVersion && run.splitVersion) {
      const key = JSON.stringify([run.datasetVersion, run.splitVersion]);
      const group = comparable.get(key) ?? [];
      group.push(loss);
      comparable.set(key, group);
    }
  }

  for (const group of comparable.values()) {
    const values = group.map(loss => loss.value);
    const min = Math.min(...values);
    const max = Math.max(...values);
    if (min === max) continue;
    for (const loss of group) {
      const t = (loss.value - min) / (max - min);
      loss.color = t <= .5
        ? `color-mix(in oklab, #60dfa0, #f4ce70 ${t * 200}%)`
        : `color-mix(in oklab, #f4ce70, #ff7868 ${(t - .5) * 200}%)`;
    }
  }
  return losses;
}

export function validationMaeChange(parent?: Run, child?: Run) {
  if (!parent || !child || parent.status !== 'completed' || child.status !== 'completed'
    || !parent.datasetVersion || parent.datasetVersion !== child.datasetVersion
    || !parent.splitVersion || parent.splitVersion !== child.splitVersion) return;

  const before = checkpointValidationMetric(parent, 'validation mae');
  const after = checkpointValidationMetric(child, 'validation mae') ?? checkpointValidationMetric(child, 'validation rgb mae');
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
