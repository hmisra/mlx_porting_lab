import type { JobStatus, AdapterEffort } from '@/lib/api';

interface JobBadgeProps {
  kind: 'job';
  status: JobStatus;
}

interface EffortBadgeProps {
  kind: 'effort';
  effort: AdapterEffort;
}

type StatusBadgeProps = (JobBadgeProps | EffortBadgeProps) & {
  className?: string;
};

const JOB_STYLES: Record<
  JobStatus,
  { label: string; cls: string; dot?: boolean }
> = {
  queued: { label: 'Queued', cls: 'border-faint/40 bg-faint/10 text-faint' },
  running: {
    label: 'Running',
    cls: 'border-accent/40 bg-accent/10 text-accent',
    dot: true,
  },
  succeeded: {
    label: 'Succeeded',
    cls: 'border-success/40 bg-success/10 text-success',
  },
  failed: { label: 'Failed', cls: 'border-danger/40 bg-danger/10 text-danger' },
};

const EFFORT_STYLES: Record<AdapterEffort, { label: string; cls: string }> = {
  very_low: {
    label: 'Very low effort',
    cls: 'border-success/40 bg-success/10 text-success',
  },
  reference_only: {
    label: 'Reference',
    cls: 'border-info/40 bg-info/10 text-info',
  },
  high: { label: 'High effort', cls: 'border-warn/40 bg-warn/10 text-warn' },
  not_implemented: {
    label: 'Not implemented',
    cls: 'border-faint/40 bg-faint/10 text-faint',
  },
};

export function StatusBadge(props: StatusBadgeProps) {
  const base =
    'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-mono uppercase tracking-wide';

  if (props.kind === 'job') {
    const s = JOB_STYLES[props.status];
    return (
      <span className={`${base} ${s.cls} ${props.className ?? ''}`}>
        {s.dot && (
          <span className="h-1.5 w-1.5 animate-pulseDot rounded-full bg-current" />
        )}
        {s.label}
      </span>
    );
  }

  const e = EFFORT_STYLES[props.effort];
  return (
    <span className={`${base} ${e.cls} ${props.className ?? ''}`}>
      {e.label}
    </span>
  );
}
