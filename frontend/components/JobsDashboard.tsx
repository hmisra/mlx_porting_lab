'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { Boxes, FolderOpen, Inbox, Terminal } from 'lucide-react';
import {
  connectToJobLogs,
  getJob,
  getJobLogs,
  listJobs,
  type Job,
} from '@/lib/api';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { Skeleton } from '@/components/ui/Skeleton';

interface JobsDashboardProps {
  initiallySelectedJobId?: string | null;
  onGoToWizard: () => void;
}

function relativeTime(iso?: string): string {
  if (!iso) return '';
  // Backend emits naive UTC ISO strings (no 'Z'); normalize so we don't
  // accidentally read them as local time.
  const normalized = /[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`;
  const then = new Date(normalized).getTime();
  if (Number.isNaN(then)) return '';
  const diff = Math.max(0, Date.now() - then);
  const s = Math.floor(diff / 1000);
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
}

const STATUS_HEADER: Record<Job['status'], string> = {
  queued: 'text-faint',
  running: 'text-accent',
  succeeded: 'text-success',
  failed: 'text-danger',
};

export default function JobsDashboard({
  initiallySelectedJobId,
  onGoToWizard,
}: JobsDashboardProps) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<Job | null>(null);
  const [logs, setLogs] = useState<string[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const logEndRef = useRef<HTMLDivElement>(null);
  const appliedInitial = useRef(false);

  const refreshJobs = useCallback(async (): Promise<Job[]> => {
    try {
      const data = await listJobs();
      const sorted = [...data].sort((a, b) =>
        b.created_at.localeCompare(a.created_at)
      );
      setJobs(sorted);
      return sorted;
    } catch {
      return [];
    } finally {
      setLoading(false);
    }
  }, []);

  // Poll the job list every 5s, but pause when the tab is hidden.
  useEffect(() => {
    let interval: ReturnType<typeof setInterval> | null = null;

    const start = () => {
      if (interval) return;
      interval = setInterval(refreshJobs, 5000);
    };
    const stop = () => {
      if (interval) {
        clearInterval(interval);
        interval = null;
      }
    };

    refreshJobs();
    if (!document.hidden) start();

    const onVisibility = () => {
      if (document.hidden) {
        stop();
      } else {
        refreshJobs();
        start();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);

    return () => {
      stop();
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [refreshJobs]);

  // Close the WebSocket whenever the selection changes or we unmount.
  useEffect(() => {
    return () => {
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [selected?.id]);

  const selectJob = useCallback(async (job: Job) => {
    // Tear down any previous stream before opening a new one.
    wsRef.current?.close();
    wsRef.current = null;

    setSelected(job);
    setLogs([]);

    // Backfill history once, then stream live lines.
    try {
      const history = await getJobLogs(job.id);
      setLogs(history.logs ?? []);
    } catch {
      // history is best-effort; the WS will replay anyway
    }

    const ws = connectToJobLogs(job.id, {
      onLine: (line) => setLogs((prev) => [...prev, line]),
    });
    wsRef.current = ws;

    // Refresh status detail (output_dir/report_path show up when finished).
    try {
      const latest = await getJob(job.id);
      setSelected((cur) => (cur?.id === latest.id ? latest : cur));
    } catch {
      /* ignore */
    }
  }, []);

  // Apply an initially-selected job once jobs have loaded.
  useEffect(() => {
    if (appliedInitial.current || !initiallySelectedJobId || jobs.length === 0) {
      return;
    }
    const match = jobs.find((j) => j.id === initiallySelectedJobId);
    if (match) {
      appliedInitial.current = true;
      void selectJob(match);
    }
  }, [initiallySelectedJobId, jobs, selectJob]);

  // Keep the selected job's status badge fresh from the polled list.
  useEffect(() => {
    if (!selected) return;
    const updated = jobs.find((j) => j.id === selected.id);
    if (updated && updated.status !== selected.status) {
      setSelected(updated);
    }
  }, [jobs, selected]);

  // Autoscroll the console to the bottom on new lines.
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ block: 'end' });
  }, [logs]);

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,360px)_1fr]">
      {/* LEFT: job list */}
      <div className="card flex max-h-[calc(100vh-12rem)] flex-col overflow-hidden">
        <div className="flex items-center gap-2 border-b border-hairline px-4 py-3">
          <Boxes className="h-4 w-4 text-accent" />
          <span className="label">Jobs</span>
          <span className="ml-auto font-mono text-xs text-faint nums">
            {jobs.length}
          </span>
        </div>

        <div className="flex-1 overflow-auto p-2">
          {loading ? (
            <div className="space-y-2 p-1">
              {Array.from({ length: 4 }).map((_, i) => (
                <Skeleton key={i} className="h-16 w-full" />
              ))}
            </div>
          ) : jobs.length === 0 ? (
            <div className="flex flex-col items-center gap-3 px-4 py-12 text-center">
              <Inbox className="h-8 w-8 text-faint" />
              <p className="text-sm text-muted">No conversions yet</p>
              <button className="btn-primary" onClick={onGoToWizard}>
                New conversion
              </button>
            </div>
          ) : (
            <div className="space-y-2">
              {jobs.map((job) => {
                const active = selected?.id === job.id;
                return (
                  <button
                    key={job.id}
                    onClick={() => selectJob(job)}
                    className={`w-full rounded-lg border p-3 text-left transition ${
                      active
                        ? 'border-accent/60 bg-accent/10'
                        : 'border-hairline bg-panel2 hover:border-accent/30'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs text-faint">
                        {job.id.slice(0, 8)}
                      </span>
                      <StatusBadge kind="job" status={job.status} />
                    </div>
                    <div className="mt-1.5 truncate font-mono text-sm text-ink">
                      {job.manifest_model_id ?? '(unknown)'}
                    </div>
                    <div className="mt-0.5 flex items-center justify-between gap-2 font-mono text-[11px] text-faint">
                      <span className="truncate">{job.adapter ?? '—'}</span>
                      <span className="shrink-0 nums">
                        {relativeTime(job.created_at)}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* RIGHT: log console */}
      <div className="card flex max-h-[calc(100vh-12rem)] flex-col overflow-hidden">
        {selected ? (
          <>
            <div className="flex items-center gap-3 border-b border-hairline px-4 py-3">
              <Terminal className="h-4 w-4 text-accent" />
              <span className="font-mono text-sm text-ink">
                {selected.id.slice(0, 8)}
              </span>
              <span className="font-mono text-xs text-faint">
                {selected.manifest_model_id}
              </span>
              <span
                className={`ml-auto font-mono text-xs ${STATUS_HEADER[selected.status]}`}
              >
                {selected.status}
              </span>
            </div>

            <div className="console flex-1 overflow-auto bg-[#070809] p-4">
              {logs.length === 0 ? (
                <div className="text-faint">Connecting to log stream…</div>
              ) : (
                logs.map((line, i) => (
                  <div
                    key={i}
                    className="whitespace-pre-wrap break-words text-muted"
                  >
                    {line}
                  </div>
                ))
              )}
              <div ref={logEndRef} />
            </div>

            {selected.status === 'succeeded' && selected.output_dir && (
              <div className="border-t border-hairline bg-panel2 px-4 py-3">
                <div className="mb-1 flex items-center gap-1.5 text-xs text-success">
                  <FolderOpen className="h-3.5 w-3.5" /> Results
                </div>
                <div className="font-mono text-[11px] text-muted">
                  output_dir: {selected.output_dir}
                </div>
                {selected.report_path && (
                  <div className="font-mono text-[11px] text-muted">
                    report_path: {selected.report_path}
                  </div>
                )}
              </div>
            )}
          </>
        ) : (
          <div className="flex flex-1 flex-col items-center justify-center gap-3 p-12 text-center">
            <Terminal className="h-8 w-8 text-faint" />
            <p className="text-sm text-muted">
              Select a job to stream its console.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
