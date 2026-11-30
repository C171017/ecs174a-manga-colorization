'use client';

import {createElement, memo, useCallback, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent} from 'react';
import {CheckCircle2, ChevronLeft, ChevronRight} from 'lucide-react';
import type {Architecture, Run, Saved} from '@/lib/contract';
import {bestEpochLosses, checkpointColorizations, latestSavedRun, validationMaeChange, type BestEpochLoss} from '@/lib/run-history';
import {architectureLayout} from '@/lib/architecture-layout';
import {branchReason, opportunityScore, opportunityWeights, trainedBaselineId, versionTreeLayout} from '@/lib/version-tree-layout';
import {Popover, PopoverContent, PopoverTrigger} from './ui/popover';

const MIN_ZOOM = .7;
const MAX_ZOOM = 1.6;
const ZOOM_STEP = 1.25;
export const versionHistoryDragThreshold = 5;

function ColorBinNote({detail, rationale}: {detail: string; rationale: string}) {
  return (
    <>
      <p>{detail}</p>
      <div className="version-link-equation">
        {createElement('math', {
          display: 'block',
          'aria-label': 'Per-pixel loss equals the negative natural logarithm of the predicted probability of the reference color bin.',
        },
          createElement('mi', null, 'ℓ'), createElement('mo', null, '='),
          createElement('mo', null, '−'), createElement('mi', null, 'ln'),
          createElement('mo', null, '('),
          createElement('msub', null, createElement('mi', null, 'p'), createElement('mi', null, 'k')),
          createElement('mo', null, ')'),
        )}
      </div>
      <p>For each pixel, <var>k</var> is the bin containing the artist’s reference color, and <var>p</var><sub>k</sub> is its predicted probability.</p>
      <p>{rationale}</p>
    </>
  );
}

const ArchitectureThumbnail = memo(function ArchitectureThumbnail({architecture}: {architecture: Architecture}) {
  const {nodes} = architectureLayout(architecture);
  const blocks = nodes.map(node => {
    const thickness = .4 + node.depth;
    const bottom = node.y + node.h / 2;
    const top = node.y - node.h / 2;
    return {
      ...node, left: node.x - thickness / 2, right: node.x + thickness / 2, top, bottom,
      offset: node.w * .28,
    };
  });
  const byId = new Map(blocks.map(block => [block.id, block]));
  const left = Math.min(...blocks.map(block => block.left)) - .5;
  const right = Math.max(...blocks.map(block => block.right + block.offset)) + .5;
  const top = Math.min(...blocks.map(block => block.top - block.offset)) - .7;
  const bottom = Math.max(...blocks.map(block => block.bottom)) + .7;

  return (
    <svg className="version-thumbnail" viewBox={`${left} ${top} ${right - left} ${bottom - top}`} aria-hidden="true">
      {architecture.edges.map(({from, to, kind}, index) => {
        const a = byId.get(from);
        const b = byId.get(to);
        if (!a || !b) return null;
        const skip = kind === 'skip';
        const middle = (a.x + b.x) / 2;
        const rise = Math.min(a.top, b.top) - .7;
        return (
          <path key={index}
            d={skip ? `M${a.x},${a.y} Q${middle},${rise} ${b.x},${b.y}`
              : `M${a.x},${a.y} L${b.x},${b.y}`}
            fill="none" stroke={skip ? '#a7bcdd' : '#bfc8d6'} strokeWidth={1}
            strokeDasharray={skip ? '2 2' : undefined} vectorEffect="non-scaling-stroke" />
        );
      })}
      {blocks.map(({id, left, right, top, bottom, offset, color}) => (
        <g key={id} fill={color} strokeLinejoin="round">
          <path d={`M${left},${top} l${offset},-${offset} h${right - left} L${right},${top} Z`} opacity={.95} />
          <path d={`M${right},${top} l${offset},-${offset} v${bottom - top} L${right},${bottom} Z`} opacity={.58} />
          <rect x={left} y={top} width={right - left} height={bottom - top} fillOpacity={.8}
            stroke="#ffffff70" strokeWidth={.6} vectorEffect="non-scaling-stroke" />
        </g>
      ))}
    </svg>
  );
});

function cardTitle(architecture: Architecture) {
  if (architecture.id === 'cnn-3-v1') return '3-conv baseline';
  if (architecture.id === trainedBaselineId) return 'TinyCNN · 3×3 · C16 · Baseline';
  if (architecture.id.startsWith('runpod-tinycnn-') && architecture.name.startsWith('RunPod · ')) {
    return architecture.name.replace('RunPod · ', 'TinyCNN · ').replace(' · identity', '');
  }
  return architecture.name;
}

type Colorization = ReturnType<typeof checkpointColorizations>[number];

function PreviewArtwork({preview, src = preview.src, alt = ''}: {preview: Colorization; src?: string; alt?: string}) {
  const {artworkCenter} = preview;
  return (
    <span className="version-colorization-panel" data-featured={preview.featured}
      data-trimmed={artworkCenter !== undefined}
      style={artworkCenter === undefined ? undefined : {'--preview-image-left': `-${artworkCenter}%`} as CSSProperties}>
      <img key={src} src={src} alt={alt} draggable={false} />
    </span>
  );
}

function VersionCard({
  architecture, selected, current, relationship, loss, pages = [], activePage, expanded, onSelect, onTogglePreview, onChangePage,
}: {
  architecture: Saved<Architecture>;
  selected: boolean;
  current: boolean;
  relationship?: string;
  loss?: BestEpochLoss;
  pages?: Colorization[];
  activePage?: string;
  expanded: boolean;
  onSelect: (id: string) => void;
  onTogglePreview: (id: string, stack: HTMLDivElement | null) => void;
  onChangePage: (pages: Colorization[], direction: -1 | 1) => void;
}) {
  const stack = useRef<HTMLDivElement>(null);
  const {id} = architecture;
  const name = cardTitle(architecture);
  const showArchitecture = `Return to architecture for ${name}`;
  const togglePreview = `${expanded ? 'Put away' : 'Enlarge'} colorization for ${name}`;
  const pageIndex = pages.findIndex(page => page.page === activePage);
  const preview = pages[pageIndex];
  const previewStatus = pageIndex < 0 ? 'Preview unavailable for this page'
    : `Preview ${pageIndex + 1} of ${pages.length}`;

  const status = loss && [
    loss.epoch ? `Best epoch ${loss.epoch}` : 'Selected checkpoint',
    `${loss.label} ${loss.value.toPrecision(7)}`,
    !loss.color && 'Gray border · no shared loss scale',
  ].filter(Boolean).join(' · ');
  const lossBadge = loss && <span className="version-card-loss" aria-hidden="true">
    {loss.shortLabel} {loss.value.toPrecision(4)}
  </span>;

  return (
    <div className="version-card-stack" ref={stack} data-selected={selected}
      data-loss={loss ? loss.color ? 'comparable' : 'unscaled' : undefined}
      style={loss?.color ? {'--checkpoint-loss-edge': loss.color} as CSSProperties : undefined}>
      <button type="button" className="version-picker-card version-architecture-card" data-version-history-region=""
        data-position={expanded ? 'rear' : 'front'}
        aria-label={expanded ? showArchitecture : name}
        aria-pressed={expanded ? undefined : selected}
        aria-description={[relationship, status, current && 'Current project version'].filter(Boolean).join(' ') || undefined}
        title={expanded ? showArchitecture : [`${architecture.name} · ${id} · SHA-256 ${architecture._hash.slice(0, 12)}`,
          relationship, status].filter(Boolean).join('\n')}
        onClick={() => expanded ? onTogglePreview(id, stack.current) : onSelect(id)}>
        {!expanded && lossBadge}
        <ArchitectureThumbnail architecture={architecture} />
        <span className="version-card-name" aria-hidden="true">{name}</span>
        {current && <CheckCircle2 size={12} className="version-card-current" aria-hidden="true" />}
      </button>
      {pages.length > 0 && <button type="button" className="version-picker-card version-colorization-card" data-version-history-region=""
        id={`version-preview-${id}`} data-position={expanded ? 'front' : 'rear'}
        aria-label={togglePreview}
        aria-description={[previewStatus, status].filter(Boolean).join(' · ')}
        title={[togglePreview, previewStatus, status].filter(Boolean).join(' · ')}
        aria-expanded={expanded}
        onClick={() => onTogglePreview(id, stack.current)}>
        <span className="version-card-artwork" aria-hidden="true">
          {preview ? <PreviewArtwork preview={preview} />
            : expanded && <span className="version-preview-unavailable">Preview unavailable for this page</span>}
        </span>
        {expanded && lossBadge}
      </button>}
      {expanded && pages.length > 1 && (
        <>
          <button type="button" className="version-preview-arrow" data-direction="previous" data-version-history-region=""
            aria-label={`Previous comparison page from ${name}`} onClick={() => onChangePage(pages, -1)}>
            <ChevronLeft size={22} aria-hidden="true" />
          </button>
          <button type="button" className="version-preview-arrow" data-direction="next" data-version-history-region=""
            aria-label={`Next comparison page from ${name}`} onClick={() => onChangePage(pages, 1)}>
            <ChevronRight size={22} aria-hidden="true" />
          </button>
        </>
      )}
    </div>
  );
}

function nodeTitle(node: {architecture?: Architecture; label: string}) {
  return node.architecture ? cardTitle(node.architecture) : node.label;
}

function describeLossChange(change: NonNullable<ReturnType<typeof validationMaeChange>>) {
  const {before, after, direction, percent, clippingDiffers} = change;
  const magnitude = percent === null ? null : Math.abs(percent);
  const decimalPlaces = clippingDiffers ? 1 : 2;
  const minimum = 10 ** -decimalPlaces;
  const amount = direction !== 'unchanged' && magnitude !== null
    ? `${magnitude < minimum ? '<' + minimum : magnitude.toFixed(decimalPlaces)}% `
    : '';
  const metric = clippingDiffers ? 'Reported validation RGB error (MAE)' : 'Validation RGB MAE';
  return `${metric} ${amount}${direction} (${before.toPrecision(6)} → ${after.toPrecision(6)}).`;
}

export default function VersionPicker({architectures, runs, selected, current, onSelect}: {
  architectures: Saved<Architecture>[];
  runs: Saved<Run>[];
  selected: string;
  current: string;
  onSelect: (id: string) => void;
}) {
  const [availableWidth, setAvailableWidth] = useState(0);
  const [expandedIds, setExpandedIds] = useState<string[]>([]);
  const [selectedPage, setSelectedPage] = useState<string>();
  const [panning, setPanning] = useState(false);
  const [zoomView, setZoomView] = useState({scale: 1, left: 0, top: 0});
  const zoom = zoomView.scale;
  const zoomHelp = useId();
  const viewport = useRef<HTMLDivElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const pendingZoom = useRef<typeof zoomView | null>(null);
  const pan = useRef<{pointer: number; x: number; y: number; left: number; top: number; dragging: boolean} | null>(null);
  const anchor = useRef<{id: string; stack: HTMLDivElement; before: DOMRect; x: number; y: number} | null>(null);
  const completedRuns = useMemo(() => runs.filter(run => run.status === 'completed'), [runs]);
  const runsByArchitecture = useMemo(() => new Map(architectures.flatMap(({id}) => {
    const run = latestSavedRun(completedRuns, id);
    return run ? [[id, run] as const] : [];
  })), [architectures, completedRuns]);
  const losses = useMemo(() => bestEpochLosses([...runsByArchitecture.values()]), [runsByArchitecture]);
  const {previews, coverage, references, initialPage} = useMemo(() => {
    const previews = new Map([...runsByArchitecture].map(([id, run]) => [id, checkpointColorizations(run)]));
    const coverage = new Map<string, number>();
    const references = new Map<string, Colorization>();
    for (const pages of previews.values()) {
      for (const preview of pages) {
        coverage.set(preview.page, (coverage.get(preview.page) ?? 0) + 1);
        if (!references.has(preview.page)) references.set(preview.page, preview);
      }
    }
    const initialPage = [...coverage].sort((a, b) => b[1] - a[1])[0]?.[0];
    return {previews, coverage, references, initialPage};
  }, [runsByArchitecture]);
  const activePage = selectedPage && coverage.has(selectedPage) ? selectedPage : initialPage;
  const reference = activePage && references.get(activePage);
  const visibleExpansions = useMemo(
    () => new Set(expandedIds.filter(id => previews.get(id)?.length)), [expandedIds, previews],
  );
  const {nodes, links, width, height} = useMemo(
    () => versionTreeLayout(architectures, availableWidth, visibleExpansions),
    [architectures, availableWidth, visibleExpansions],
  );
  const comparisonCard = nodes.find(node => visibleExpansions.has(node.key)) ?? nodes.find(node => node.architecture);

  const changeZoom = useCallback((factor: number | null, pointer?: {x: number; y: number}) => {
    const scroll = viewport.current;
    const canvas = frame.current;
    if (!scroll || !canvas) return;

    const pending = pendingZoom.current;
    const previous = pending?.scale ?? zoom;
    const scale = factor === null ? 1 : Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, previous * factor));
    if (scale === previous) return;

    const x = pointer?.x ?? scroll.clientWidth / 2;
    const y = pointer?.y ?? scroll.clientHeight / 2;
    const left = pending?.left ?? scroll.scrollLeft;
    const top = pending?.top ?? scroll.scrollTop;
    const ratio = scale / previous;
    // Keep the same point in the tree under the pointer or the center of the viewport.
    const next = {
      scale,
      left: canvas.offsetLeft + (left + x - canvas.offsetLeft) * ratio - x,
      top: canvas.offsetTop + (top + y - canvas.offsetTop) * ratio - y,
    };
    pendingZoom.current = next;
    setZoomView(next);
  }, [zoom]);

  function onZoomKey(event: KeyboardEvent<HTMLDivElement>) {
    if (event.ctrlKey || event.metaKey || event.altKey || event.target !== event.currentTarget) return;
    switch (event.key) {
      case '+': case '=': changeZoom(ZOOM_STEP); break;
      case '-': changeZoom(1 / ZOOM_STEP); break;
      case '0': changeZoom(null); break;
      default: return;
    }
    event.preventDefault();
  }

  function togglePreview(id: string, stack: HTMLDivElement | null) {
    const scroll = viewport.current;
    if (scroll && stack) {
      const before = stack.getBoundingClientRect();
      const view = scroll.getBoundingClientRect();
      anchor.current = {id, stack, before,
        x: before.left + before.width / 2 - view.left,
        y: before.top + before.height / 2 - view.top};
    }
    setExpandedIds(ids => ids.includes(id) ? ids.filter(open => open !== id) : [...ids, id]);
  }

  function changePreviewPage(pages: Colorization[], direction: -1 | 1) {
    setSelectedPage(previous => {
      const current = previous && coverage.has(previous) ? previous : initialPage;
      const index = pages.findIndex(page => page.page === current);
      const next = index < 0 ? (direction === 1 ? 0 : pages.length - 1)
        : (index + direction + pages.length) % pages.length;
      return pages[next].page;
    });
  }

  function startPan(event: PointerEvent<HTMLDivElement>) {
    if (event.pointerType !== 'mouse' || event.button !== 0 ||
      (event.target instanceof Element && event.target.closest('button'))) return;
    const scroll = event.currentTarget;
    pan.current = {pointer: event.pointerId, x: event.clientX, y: event.clientY,
      left: scroll.scrollLeft, top: scroll.scrollTop, dragging: false};
    scroll.setPointerCapture(event.pointerId);
  }

  function movePan(event: PointerEvent<HTMLDivElement>) {
    const gesture = pan.current;
    if (gesture?.pointer !== event.pointerId) return;
    const dx = event.clientX - gesture.x;
    const dy = event.clientY - gesture.y;
    if (!gesture.dragging) {
      if (Math.hypot(dx, dy) <= versionHistoryDragThreshold) return;
      gesture.dragging = true;
      setPanning(true);
    }
    event.currentTarget.scrollLeft = gesture.left - dx;
    event.currentTarget.scrollTop = gesture.top - dy;
  }

  function stopPan(event: PointerEvent<HTMLDivElement>) {
    if (pan.current?.pointer !== event.pointerId) return;
    pan.current = null;
    setPanning(false);
  }

  const branches = links.map(({parent, child, grouped}) => {
    const lossChange = parent.architecture && child.architecture
      ? validationMaeChange(runsByArchitecture.get(parent.key), runsByArchitecture.get(child.key))
      : undefined;
    const endY = child.y + child.height;
    const middleY = (parent.y + endY) / 2;
    // The question marks sit closer to the child so they stay apart on shared branches.
    const t = 0.72;
    const x = parent.x + (child.x - parent.x) * t * t * (3 - 2 * t);
    const y = parent.y + (endY - parent.y) * (1.5 * t * (1 - t) + t ** 3);
    return {parent, child, grouped, lossChange, x, y,
      path: `M ${parent.x} ${parent.y} C ${parent.x} ${middleY}, ${child.x} ${middleY}, ${child.x} ${endY}`};
  });
  useLayoutEffect(() => {
    const measure = () => setAvailableWidth(window.innerWidth - 40);
    measure();
    window.addEventListener('resize', measure);
    return () => window.removeEventListener('resize', measure);
  }, []);

  useLayoutEffect(() => {
    const scroll = viewport.current;
    const canvas = frame.current;
    if (!scroll || !canvas || !availableWidth) return;
    scroll.scrollLeft = canvas.offsetLeft + (canvas.offsetWidth - scroll.clientWidth) / 2;
    scroll.scrollTop = canvas.offsetTop + canvas.offsetHeight - scroll.clientHeight;
  }, [availableWidth]);

  useLayoutEffect(() => {
    const scroll = viewport.current;
    const next = pendingZoom.current;
    if (!scroll || next !== zoomView) return;
    scroll.scrollLeft = next.left;
    scroll.scrollTop = next.top;
    pendingZoom.current = null;
  }, [zoomView]);

  useLayoutEffect(() => {
    const scroll = viewport.current;
    if (!scroll) return;
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey || !event.deltaY) return;
      event.preventDefault();
      const bounds = scroll.getBoundingClientRect();
      const unit = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16
        : event.deltaMode === WheelEvent.DOM_DELTA_PAGE ? scroll.clientHeight : 1;
      changeZoom(Math.exp(-event.deltaY * unit * .005), {
        x: event.clientX - bounds.left,
        y: event.clientY - bounds.top,
      });
    };
    scroll.addEventListener('wheel', onWheel, {passive: false});
    return () => scroll.removeEventListener('wheel', onWheel);
  }, [changeZoom]);

  useLayoutEffect(() => {
    const point = anchor.current;
    anchor.current = null;
    const scroll = viewport.current;
    const canvas = frame.current;
    const node = point && nodes.find(item => item.key === point.id);
    if (!point || !scroll || !canvas || !node) return;

    const centerX = canvas.offsetLeft + node.x * zoom;
    const centerY = canvas.offsetTop + (node.y + node.height / 2) * zoom;
    const margin = 18;
    // Hold the clicked card in place when possible and bring its full size into view.
    const viewX = Math.max(0, (scroll.clientWidth - node.width * zoom) / 2 - margin);
    const viewY = Math.max(0, (scroll.clientHeight - node.height * zoom) / 2 - margin);
    const x = Math.max(-viewX, Math.min(viewX, point.x - scroll.clientWidth / 2));
    const y = Math.max(-viewY, Math.min(viewY, point.y - scroll.clientHeight / 2));
    scroll.scrollLeft = centerX - scroll.clientWidth / 2 - x;
    scroll.scrollTop = centerY - scroll.clientHeight / 2 - y;

    const {stack, before} = point;
    const preview = stack.querySelector('.version-colorization-card');
    for (const element of [stack, preview]) {
      element?.getAnimations().find(animation => animation.id === 'version-preview-resize')?.cancel();
    }
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const after = stack.getBoundingClientRect();
    const position = `translate(${(before.left - after.left) / zoom}px, ${(before.top - after.top) / zoom}px)`;
    const scale = `scale(${before.width / after.width}, ${before.height / after.height})`;
    const duration = 260;
    // Layout is already final. Animate the stack from its previous visual bounds.
    stack.animate([
      {transform: `${position} ${scale}`, zIndex: 2},
      {transform: 'none', zIndex: 2},
    ], {id: 'version-preview-resize', duration, easing: 'cubic-bezier(.2, .7, .2, 1)'});
    if (!visibleExpansions.has(point.id)) {
      // Keep the image visible as it shrinks, then tuck it behind the architecture.
      preview?.animate([
        {zIndex: 2, opacity: 1, offset: 0, easing: 'step-end'},
        {zIndex: 2, opacity: 1, offset: .48},
        {zIndex: 2, opacity: 0, offset: .8, easing: 'step-end'},
        {zIndex: 0, opacity: 1, offset: 1},
      ], {id: 'version-preview-resize', duration});
    }
  }, [nodes, visibleExpansions, zoom]);

  return (
    <>
    {losses.size > 0 && <div className="version-loss-legend" data-version-history-region="">
      <strong>Best-epoch validation loss</strong>
      {[...losses.values()].some(loss => loss.color) && <span>Lower MAE <i aria-hidden="true" /> Higher MAE</span>}
    </div>}
    {reference && <figure className="version-reference" data-version-history-region="">
      <div className="version-reference-art"
        style={comparisonCard ? {aspectRatio: `${comparisonCard.width} / ${comparisonCard.height}`} : undefined}>
        <PreviewArtwork preview={reference} src={reference.reference} alt="Original colors on the selected comparison page" />
      </div>
    </figure>}
    <div className="version-tree-viewport" ref={viewport} role="region" aria-label="Version tree canvas" aria-describedby={zoomHelp}
      tabIndex={0} data-panning={panning} onPointerDown={startPan} onPointerMove={movePan}
      onPointerUp={stopPan} onPointerCancel={stopPan} onLostPointerCapture={stopPan} onKeyDown={onZoomKey}>
      <span id={zoomHelp} hidden>Control-scroll to zoom at the pointer. Press plus or minus to zoom, or zero to reset. Click open space or press Escape to close history.</span>
      <div className="version-tree-plane">
      <div className="version-tree-frame" style={{width: width * zoom, height: height * zoom}} ref={frame}>
      <div className="version-tree" style={{width, height, transform: `scale(${zoom})`}}>
        <svg className="version-tree-connectors" width={width} height={height} aria-hidden="true">
          {branches.map(({child, grouped, lossChange, path}) => {
            const direction = lossChange?.direction;
            // Use the same scale across the tree, with full color at a 10% change.
            const magnitude = Math.min(Math.abs(lossChange?.percent ?? 10), 10);
            const intensity = 40 + 6 * magnitude;
            const stroke = direction && direction !== 'unchanged'
              ? `color-mix(in oklab, var(--version-loss-color) ${intensity}%, #a9a3b0)`
              : undefined;
            return <path key={child.key} data-grouped={grouped} data-proposed={Boolean(child.proposal)}
              data-loss-change={direction} style={{stroke}} d={path} />;
          })}
        </svg>
        <ul className="version-tree-nodes" aria-label="Architecture history">
          {nodes.map(({key, label, architecture: saved, proposal, parentArchitecture, change, x, y, width, height}) => {
            const parentLabel = parentArchitecture && `${proposal ? 'Planned from' : 'Parent version'}: ${cardTitle(parentArchitecture)}`;
            const relationship = parentLabel && `${parentLabel}.${change ? ' ' + change : ''}`;
            const rating = proposal?.opportunity;
            const breakdown = rating && [
              `Fit ${rating.fit}/5 (${opportunityWeights.fit}%)`,
              `Feasibility ${rating.feasibility}/5 (${opportunityWeights.feasibility}%)`,
              `Evidence ${rating.evidence}/5 (${opportunityWeights.evidence}%)`,
            ].join(' · ');
            const proposalDescription = proposal && [parentLabel, proposal.detail, proposal.rationale,
              breakdown && `Estimated priority. ${breakdown}`].filter(Boolean).join('\n');
            const run = saved && runsByArchitecture.get(saved.id);
            return (
              <li key={key} className="version-tree-node" style={{left: x - width / 2, top: y, width, height}}
                aria-description={proposalDescription}>
                {saved ? (
                  <VersionCard architecture={saved} selected={saved.id === selected} current={saved.id === current}
                    loss={run && losses.get(run.id)} relationship={relationship}
                    pages={previews.get(saved.id)} activePage={activePage} expanded={visibleExpansions.has(saved.id)}
                    onSelect={onSelect} onTogglePreview={togglePreview} onChangePage={changePreviewPage} />
                ) : rating ? (
                  <div className="version-proposal-card" title={proposalDescription} data-version-history-region="">
                    <span>Proposal</span>
                    <strong>{label}</strong>
                    <span className="version-proposal-score">Opportunity {opportunityScore(rating)}/100</span>
                  </div>
                ) : <span className="version-tree-label" data-version-history-region="">{label}</span>}
              </li>
            );
          })}
        </ul>
        {branches.map(({parent, child, lossChange, x, y}) => {
          const from = nodeTitle(parent);
          const to = nodeTitle(child);
          return (
            <Popover key={child.key}>
              <PopoverTrigger className="version-link-info" data-proposed={Boolean(child.proposal)} data-version-history-region=""
                style={{left: x, top: y}} aria-label={`Why does ${from} branch to ${to}?`}>?</PopoverTrigger>
              <PopoverContent className="version-link-note" aria-label={`${from} to ${to}`} data-version-history-region=""
                side="top" sideOffset={8} collisionPadding={12} hideWhenDetached
                onInteractOutside={event=>{
                  const original=event.detail.originalEvent;
                  const target=original.target;
                  // The workspace handles backdrop clicks, including the margin around this note.
                  if(target===viewport.current||(original.type==='pointerdown'&&target instanceof Element
                    &&target.closest('.lab-workspace')&&!target.closest('button,a[href]')))event.preventDefault();
                }}
                onEscapeKeyDown={event => event.stopPropagation()}>
                <strong>{from} → {to}</strong>
                {child.key === 'proposal:color-bins' && child.proposal
                  ? <ColorBinNote detail={child.proposal.detail} rationale={child.proposal.rationale} />
                  : <p>{branchReason(parent, child)}</p>}
                {lossChange && <p>{describeLossChange(lossChange)}</p>}
                {lossChange?.clippingDiffers && <p>This run clipped its RGB predictions before scoring.
                  Clipping the baseline could only lower its error.</p>}
              </PopoverContent>
            </Popover>
          );
        })}
      </div>
      </div>
      </div>
    </div>
    </>
  );
}
