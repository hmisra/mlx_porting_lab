'use client';

import { useState } from 'react';
import { Sparkles, Wand2 } from 'lucide-react';
import { toast } from 'sonner';
import { generateHiDream, type GenerationResponse } from '@/lib/api';

interface HiDreamPlaygroundProps {
  online: boolean;
}

export function HiDreamPlayground({ online }: HiDreamPlaygroundProps) {
  const [modelPath, setModelPath] = useState('artifacts/hidream_o1_image');
  const [prompt, setPrompt] = useState(
    'a beautiful neon rose on dark background, highly detailed'
  );
  const [width, setWidth] = useState(512);
  const [height, setHeight] = useState(512);
  const [numSteps, setNumSteps] = useState(8);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<GenerationResponse | null>(null);

  const run = async () => {
    setBusy(true);
    try {
      const res = await generateHiDream({
        model_path: modelPath,
        prompt,
        width,
        height,
        num_steps: numSteps,
      });
      setResult(res);
      toast.success(res.message ?? 'Request acknowledged');
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(`Generation request failed: ${msg}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      <section className="card space-y-5 p-5">
        <div className="flex items-center gap-2">
          <Wand2 className="h-4 w-4 text-accent" />
          <h3 className="font-display text-base font-semibold">
            HiDream generation
          </h3>
        </div>

        <div>
          <label className="mb-1 block text-xs text-muted">model_path</label>
          <input
            className="input font-mono"
            value={modelPath}
            onChange={(e) => setModelPath(e.target.value)}
          />
        </div>

        <div>
          <label className="mb-1 block text-xs text-muted">prompt</label>
          <textarea
            className="input min-h-[88px] resize-y"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </div>

        <div className="grid grid-cols-3 gap-3">
          <div>
            <label className="mb-1 block text-xs text-muted">width</label>
            <input
              type="number"
              className="input nums font-mono"
              value={width}
              onChange={(e) => setWidth(Number(e.target.value))}
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-muted">height</label>
            <input
              type="number"
              className="input nums font-mono"
              value={height}
              onChange={(e) => setHeight(Number(e.target.value))}
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-muted">num_steps</label>
            <input
              type="number"
              className="input nums font-mono"
              value={numSteps}
              onChange={(e) => setNumSteps(Number(e.target.value))}
            />
          </div>
        </div>

        <button
          className="btn-primary w-full justify-center"
          onClick={run}
          disabled={busy || !online}
          title={!online ? 'Backend offline' : undefined}
        >
          <Sparkles className="h-4 w-4" />
          {busy ? 'Generating…' : 'Generate'}
        </button>
      </section>

      <section className="card flex flex-col p-5">
        <div className="mb-4 flex items-center gap-2">
          <span className="label">Result</span>
          <span className="ml-auto rounded-full border border-warn/40 bg-warn/10 px-2 py-0.5 font-mono text-[11px] uppercase tracking-wide text-warn">
            Preview / stub
          </span>
        </div>

        {result ? (
          <div className="space-y-3">
            <div className="rounded-lg border border-info/30 bg-info/10 p-4">
              <div className="font-mono text-xs text-info">
                status: {result.status}
              </div>
              <p className="mt-2 text-sm text-ink">{result.message}</p>
            </div>
            <pre className="console overflow-auto rounded-lg border border-hairline bg-[#070809] p-3 text-muted">
              {JSON.stringify(result, null, 2)}
            </pre>
          </div>
        ) : (
          <div className="flex flex-1 flex-col items-center justify-center gap-2 text-center text-muted">
            <Sparkles className="h-7 w-7 text-faint" />
            <p className="text-sm">
              The backend returns an acknowledgement (implemented: false). Run a
              request to see the response.
            </p>
          </div>
        )}
      </section>
    </div>
  );
}
