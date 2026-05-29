'use client';

import { useCallback, useEffect, useState } from 'react';
import {
  Boxes,
  LayoutDashboard,
  Layers,
  PlusCircle,
  ListChecks,
  Sparkles,
  RefreshCw,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { getAdapters, type AdapterInfo } from '@/lib/api';
import { useBackendHealth } from '@/hooks/useBackendHealth';
import {
  BackendStatusBanner,
  BackendStatusPill,
} from '@/components/BackendStatusBanner';
import { AdapterGallery } from '@/components/AdapterGallery';
import { ConversionWizard } from '@/components/ConversionWizard';
import JobsDashboard from '@/components/JobsDashboard';
import { HiDreamPlayground } from '@/components/HiDreamPlayground';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { Skeleton } from '@/components/ui/Skeleton';

type View = 'overview' | 'adapters' | 'new' | 'jobs' | 'hidream';

interface NavTarget {
  adapter?: string;
  jobId?: string;
}

const NAV: { id: View; label: string; icon: LucideIcon }[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'adapters', label: 'Adapters', icon: Layers },
  { id: 'new', label: 'New conversion', icon: PlusCircle },
  { id: 'jobs', label: 'Jobs', icon: ListChecks },
  { id: 'hidream', label: 'HiDream', icon: Sparkles },
];

export default function StudioPage() {
  const [view, setView] = useState<View>('overview');
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [wizardAdapter, setWizardAdapter] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const { online } = useBackendHealth();

  const loadAdapters = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getAdapters();
      setAdapters(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAdapters();
  }, [loadAdapters]);

  // Re-fetch adapters once the backend comes online if the first attempt failed.
  useEffect(() => {
    if (online && error) {
      loadAdapters();
    }
  }, [online, error, loadAdapters]);

  const navigate = useCallback((target: View, opts?: NavTarget) => {
    if (opts?.adapter !== undefined) setWizardAdapter(opts.adapter);
    if (opts?.jobId !== undefined) setSelectedJobId(opts.jobId);
    setView(target);
  }, []);

  return (
    <div className="flex min-h-screen">
      {/* Sidebar */}
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-hairline bg-panel/70 px-4 py-5 backdrop-blur md:flex">
        <div className="mb-8 flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-accent/30 bg-accent/15 text-accent">
            <Boxes className="h-4.5 w-4.5" />
          </div>
          <div className="leading-tight">
            <div className="font-display text-sm font-semibold tracking-tight text-ink">
              mlx·porting·lab
            </div>
            <span className="font-mono text-[9px] uppercase tracking-[0.2em] text-faint">
              Studio
            </span>
          </div>
        </div>

        <nav className="flex flex-col gap-1">
          {NAV.map((item) => {
            const Icon = item.icon;
            const active = view === item.id;
            return (
              <button
                key={item.id}
                onClick={() => navigate(item.id)}
                className={`flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition ${
                  active
                    ? 'border border-accent/30 bg-accent/10 text-accent'
                    : 'border border-transparent text-muted hover:border-hairline hover:text-ink'
                }`}
              >
                <Icon className="h-4 w-4" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="mt-auto pt-6 font-mono text-[10px] leading-relaxed text-faint">
          Port PyTorch / HF models
          <br />
          to Apple MLX.
        </div>
      </aside>

      {/* Main column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <BackendStatusBanner />

        {/* Top bar */}
        <header className="flex items-center gap-3 border-b border-hairline bg-panel/40 px-5 py-3 backdrop-blur md:px-8">
          {/* Mobile nav */}
          <nav className="flex gap-1 overflow-x-auto md:hidden">
            {NAV.map((item) => (
              <button
                key={item.id}
                onClick={() => navigate(item.id)}
                className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs ${
                  view === item.id
                    ? 'bg-accent/10 text-accent'
                    : 'text-muted'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
          <h1 className="hidden font-display text-base font-semibold text-ink md:block">
            {NAV.find((n) => n.id === view)?.label}
          </h1>
          <div className="ml-auto">
            <BackendStatusPill />
          </div>
        </header>

        {/* Content */}
        <main className="flex-1 px-5 py-6 md:px-8 md:py-8">
          {view === 'overview' && (
            <Overview
              adapters={adapters}
              loading={loading}
              error={error}
              online={online}
              onRetry={loadAdapters}
              navigate={navigate}
            />
          )}

          {view === 'adapters' && (
            <AdapterGallery
              adapters={adapters}
              loading={loading}
              error={error}
              online={online}
              onRetry={loadAdapters}
              onStart={(adapter) => navigate('new', { adapter })}
            />
          )}

          {view === 'new' && (
            <ConversionWizard
              adapters={adapters}
              online={online}
              preselectedAdapter={wizardAdapter}
              onCreated={(jobId) => navigate('jobs', { jobId })}
            />
          )}

          {view === 'jobs' && (
            <JobsDashboard
              initiallySelectedJobId={selectedJobId}
              onGoToWizard={() => navigate('new')}
            />
          )}

          {view === 'hidream' && <HiDreamPlayground online={online} />}
        </main>
      </div>
    </div>
  );
}

/* ----------------------------- Overview ----------------------------- */

function Overview({
  adapters,
  loading,
  error,
  online,
  onRetry,
  navigate,
}: {
  adapters: AdapterInfo[];
  loading: boolean;
  error: string | null;
  online: boolean;
  onRetry: () => void;
  navigate: (view: View, opts?: NavTarget) => void;
}) {
  const usable = adapters.filter((a) => a.effort !== 'not_implemented').length;

  const stats = [
    {
      label: 'Backend',
      value: online ? 'Online' : 'Offline',
      hint: online ? 'reachable' : 'not reachable',
      tone: online ? 'text-success' : 'text-danger',
    },
    {
      label: 'Adapters',
      value: loading ? '—' : String(adapters.length),
      hint: `${usable} ready to run`,
      tone: 'text-ink',
    },
    {
      label: 'Pipeline',
      value: 'Native',
      hint: 'mlx 0.31.2',
      tone: 'text-accent',
    },
  ];

  return (
    <div className="space-y-8">
      <section>
        <h2 className="font-display text-2xl font-semibold tracking-tight text-ink">
          Port models to Apple MLX
        </h2>
        <p className="mt-1 max-w-2xl text-sm text-muted">
          Define a manifest, pick an adapter, and run a real conversion +
          validation pipeline with a live console.
        </p>
      </section>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        {stats.map((s, i) => (
          <div
            key={s.label}
            className="card animate-fadeUp p-5"
            style={{ animationDelay: `${i * 60}ms` }}
          >
            <div className="label">{s.label}</div>
            <div
              className={`mt-2 font-display text-2xl font-semibold ${s.tone}`}
            >
              {s.value}
            </div>
            <div className="mt-1 font-mono text-[11px] text-faint">{s.hint}</div>
          </div>
        ))}
      </div>

      <section>
        <div className="mb-3 flex items-center justify-between">
          <h3 className="font-display text-base font-semibold text-ink">
            Adapters
          </h3>
          <button
            onClick={() => navigate('adapters')}
            className="text-xs text-accent transition hover:underline"
          >
            View all
          </button>
        </div>

        {loading ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {Array.from({ length: 3 }).map((_, i) => (
              <div key={i} className="card space-y-3 p-5">
                <Skeleton className="h-5 w-36" />
                <Skeleton className="h-4 w-full" />
                <Skeleton className="h-4 w-2/3" />
              </div>
            ))}
          </div>
        ) : error ? (
          <div className="card flex flex-col items-center gap-3 p-8 text-center">
            <p className="text-sm text-danger">Could not load adapters.</p>
            <p className="max-w-md font-mono text-xs text-faint">{error}</p>
            <button className="btn-ghost" onClick={onRetry}>
              <RefreshCw className="h-4 w-4" /> Retry
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {adapters.slice(0, 3).map((a, i) => (
              <button
                key={a.name}
                onClick={() =>
                  a.effort !== 'not_implemented'
                    ? navigate('new', { adapter: a.name })
                    : navigate('adapters')
                }
                className="card card-hover animate-fadeUp p-5 text-left"
                style={{ animationDelay: `${i * 60}ms` }}
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="font-display text-base font-semibold text-ink">
                    {a.display_name}
                  </span>
                  <StatusBadge kind="effort" effort={a.effort} />
                </div>
                <p className="mt-2 line-clamp-2 text-sm text-muted">
                  {a.description}
                </p>
              </button>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
