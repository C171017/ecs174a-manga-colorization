import type {Run} from './contract';

export const reviewVersion = 'manga-color-v1-gpt-6.2-sol';
export const reviewJudge = 'gpt-6.2-sol';
export const reviewPages = [70, 71, 72, 73, 74, 75].map(n => 'data/train-00036-of-00043.parquet:1:' + n);
const referenceDataset = 'MichaelP84/manga-colorization-dataset@a4f5be088cc1c47460f0bc07cafe8328e4ac8897';
export const components = ['color', 'coverage', 'boundaries', 'ink'] as const;
export type PageRating = {sampleId: string} & Record<typeof components[number], number>;
export type VisualQuality = {score: number; pages: number; benchmark: boolean; version: string};

export function reviewSelection(run: Run) {
  const valid = run.samples.filter(s => s.split === 'validation' && s.datasetVersion === run.datasetVersion && s.checkpoint === run.checkpoint);
  const lookup = new Map(valid.map(s => [s.provenance?.sourcePairId ??
    s.notes?.match(/^(?:Original source |Source pair: )([^;]+);/)?.[1], s]));
  const matched = run.datasetVersion === referenceDataset
    ? reviewPages.flatMap(id => {const sample = lookup.get(id); return sample ? [sample] : [];}) : [];
  return matched.length ? {samples: matched, benchmark: true}
    : {samples: [...valid].sort((a, b) => a.id.localeCompare(b.id)).slice(0, reviewPages.length), benchmark: false};
}

export function qualitySummary(ratings: PageRating[], benchmark: boolean): VisualQuality {
  const total = ratings.reduce((sum, row) => sum + components.reduce((n, key) => n + row[key], 0), 0);
  return {score: Math.round(total / ratings.length), pages: ratings.length, benchmark, version: reviewVersion};
}
