'use client';

import { useMemo, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Lock,
  Play,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { toast } from 'sonner';
import type {
  AdapterInfo,
  Command,
  PortManifest,
  ValidateResponse,
} from '@/lib/api';
import { createJob, validateManifest } from '@/lib/api';
import { StatusBadge } from '@/components/ui/StatusBadge';

interface ConversionWizardProps {
  adapters: AdapterInfo[];
  online: boolean;
  preselectedAdapter?: string | null;
  onCreated: (jobId: string) => void;
}

type SourceMode = 'hf' | 'local';

const DTYPES = ['fp16', 'bf16', 'fp32'] as const;
const QUANTS = ['none', 'q8', 'q4'] as const;
const COMMANDS: Command[] = [
  'convert-and-validate',
  'convert',
  'validate',
  'inspect',
];

/** Per-adapter seed defaults for the structured form. */
function seedFor(adapter: string): {
  manifest: PortManifest;
  sourceMode: SourceMode;
} {
  switch (adapter) {
    case 'hf_mlx_lm':
      return {
        sourceMode: 'hf',
        manifest: {
          model_id: 'qwen2_0_5b',
          adapter,
          source: { hf_repo: 'Qwen/Qwen2.5-0.5B-Instruct', local: false },
          target: { output_dir: 'artifacts/qwen2_0_5b', dtype: 'bf16', quantization: null },
          validation: {
            strict_load: true,
            parity: {
              enabled: false,
              tolerance: { max_abs_error: 1e-5, cosine_similarity: 0.99999 },
            },
            smoke: { enabled: true, optional: false },
          },
        },
      };
    case 'synthetic_tiny':
      return {
        sourceMode: 'local',
        manifest: {
          model_id: 'synthetic_tiny',
          adapter,
          source: { local: true, hf_repo: null },
          target: { output_dir: 'artifacts/synthetic_tiny', dtype: 'fp32', quantization: null },
          validation: {
            strict_load: true,
            parity: {
              enabled: true,
              tolerance: { max_abs_error: 1e-5, cosine_similarity: 0.99999 },
            },
            smoke: { enabled: false, optional: false },
          },
        },
      };
    case 'hidream':
      return {
        sourceMode: 'hf',
        manifest: {
          model_id: 'hidream_o1_image',
          adapter,
          source: { hf_repo: 'HiDream-ai/HiDream-O1-Image-Dev', local: false },
          target: { output_dir: 'artifacts/hidream_o1_image', dtype: 'fp16', quantization: 'q8' },
          validation: {
            strict_load: false,
            parity: {
              enabled: false,
              tolerance: { max_abs_error: 1e-5, cosine_similarity: 0.99999 },
            },
            smoke: { enabled: true, optional: false },
          },
        },
      };
    default:
      return {
        sourceMode: 'hf',
        manifest: {
          model_id: adapter,
          adapter,
          source: { hf_repo: '', local: false },
          target: { output_dir: `artifacts/${adapter}`, dtype: 'fp16', quantization: null },
          validation: {
            strict_load: true,
            parity: {
              enabled: false,
              tolerance: { max_abs_error: 1e-5, cosine_similarity: 0.99999 },
            },
            smoke: { enabled: false, optional: false },
          },
        },
      };
  }
}

function Toggle({
  checked,
  onChange,
  label,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={() => onChange(!checked)}
      className="flex items-center gap-2 text-sm text-ink"
    >
      <span
        className={`relative inline-flex h-5 w-9 items-center rounded-full border transition ${
          checked
            ? 'border-accent/50 bg-accent/25'
            : 'border-hairline bg-canvas'
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 transform rounded-full transition ${
            checked ? 'translate-x-4 bg-accent' : 'translate-x-1 bg-faint'
          }`}
        />
      </span>
      {label}
    </button>
  );
}

export function ConversionWizard({
  adapters,
  online,
  preselectedAdapter,
  onCreated,
}: ConversionWizardProps) {
  const usableAdapters = adapters.filter(
    (a) => a.effort !== 'not_implemented'
  );

  const initialAdapter =
    preselectedAdapter && usableAdapters.some((a) => a.name === preselectedAdapter)
      ? preselectedAdapter
      : usableAdapters[0]?.name ?? 'hf_mlx_lm';

  const seed = seedFor(initialAdapter);
  const [manifest, setManifest] = useState<PortManifest>(seed.manifest);
  const [sourceMode, setSourceMode] = useState<SourceMode>(seed.sourceMode);
  const [command, setCommand] = useState<Command>('convert-and-validate');
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [validation, setValidation] = useState<ValidateResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  /** Patch helper preserving nested structure. */
  const patch = (fn: (m: PortManifest) => PortManifest) => {
    setManifest((m) => fn(structuredClone(m)));
    setValidation(null);
  };

  const selectAdapter = (name: string) => {
    const next = seedFor(name);
    setManifest(next.manifest);
    setSourceMode(next.sourceMode);
    setValidation(null);
  };

  const setSourceModeAndClear = (mode: SourceMode) => {
    setSourceMode(mode);
    patch((m) => {
      if (mode === 'local') {
        m.source.local = true;
        m.source.hf_repo = null;
      } else {
        m.source.local = false;
        if (m.source.hf_repo == null) m.source.hf_repo = '';
      }
      return m;
    });
  };

  const jsonPreview = useMemo(
    () => JSON.stringify(manifest, null, 2),
    [manifest]
  );

  const runValidate = async () => {
    setValidating(true);
    try {
      const res = await validateManifest(manifest);
      setValidation(res);
      if (res.valid) {
        toast.success('Manifest is valid');
      } else {
        toast.error(`Invalid manifest: ${res.error ?? 'unknown error'}`);
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setValidation({ valid: false, error: msg });
      toast.error(`Validation request failed: ${msg}`);
    } finally {
      setValidating(false);
    }
  };

  const runCreate = async () => {
    setSubmitting(true);
    try {
      const res = await createJob({ manifest, command });
      toast.success(`Conversion queued (${res.job_id.slice(0, 8)})`);
      onCreated(res.job_id);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(`Failed to start conversion: ${msg}`);
    } finally {
      setSubmitting(false);
    }
  };

  const submitDisabled =
    !online || submitting || validation?.valid === false;

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1fr_minmax(0,420px)]">
      {/* LEFT: form */}
      <div className="space-y-6">
        {/* Step 1: adapter */}
        <section className="card p-5">
          <div className="mb-4 flex items-center gap-2">
            <span className="label">Step 1</span>
            <h3 className="font-display text-base font-semibold">Adapter</h3>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {adapters.map((a) => {
              const disabled = a.effort === 'not_implemented';
              const active = manifest.adapter === a.name;
              return (
                <button
                  key={a.name}
                  type="button"
                  disabled={disabled}
                  onClick={() => selectAdapter(a.name)}
                  className={`flex items-start justify-between gap-2 rounded-lg border p-3 text-left transition ${
                    active
                      ? 'border-accent/60 bg-accent/10'
                      : 'border-hairline hover:border-accent/30'
                  } ${disabled ? 'cursor-not-allowed opacity-50' : ''}`}
                >
                  <div>
                    <div className="flex items-center gap-1.5 text-sm font-medium text-ink">
                      {disabled && <Lock className="h-3.5 w-3.5 text-faint" />}
                      {a.display_name}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-faint">
                      {a.name}
                    </div>
                  </div>
                  <StatusBadge kind="effort" effort={a.effort} />
                </button>
              );
            })}
          </div>
        </section>

        {/* Step 2: manifest */}
        <section className="card space-y-6 p-5">
          <div className="flex items-center gap-2">
            <span className="label">Step 2</span>
            <h3 className="font-display text-base font-semibold">Manifest</h3>
          </div>

          {/* Model */}
          <div>
            <p className="label mb-2">Model</p>
            <label className="mb-1 block text-xs text-muted">model_id</label>
            <input
              className="input font-mono"
              value={manifest.model_id}
              onChange={(e) =>
                patch((m) => {
                  m.model_id = e.target.value;
                  return m;
                })
              }
              placeholder="my_model"
            />
          </div>

          {/* Source */}
          <div className="space-y-3">
            <p className="label">Source</p>
            <div className="flex gap-4 text-sm">
              <label className="flex items-center gap-2">
                <input
                  type="radio"
                  name="sourceMode"
                  checked={sourceMode === 'hf'}
                  onChange={() => setSourceModeAndClear('hf')}
                  className="accent-accent"
                />
                HF repo
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="radio"
                  name="sourceMode"
                  checked={sourceMode === 'local'}
                  onChange={() => setSourceModeAndClear('local')}
                  className="accent-accent"
                />
                Local
              </label>
            </div>

            {sourceMode === 'hf' ? (
              <div>
                <label className="mb-1 block text-xs text-muted">hf_repo</label>
                <input
                  className="input font-mono"
                  value={manifest.source.hf_repo ?? ''}
                  onChange={(e) =>
                    patch((m) => {
                      m.source.hf_repo = e.target.value;
                      return m;
                    })
                  }
                  placeholder="Org/Model-Name"
                />
              </div>
            ) : (
              <p className="rounded-lg border border-hairline bg-canvas px-3 py-2 font-mono text-xs text-muted">
                local: true — weights are sourced from the local working tree.
              </p>
            )}

            {/* Advanced source files */}
            <button
              type="button"
              onClick={() => setAdvancedOpen((v) => !v)}
              className="flex items-center gap-1 text-xs text-muted transition hover:text-ink"
            >
              {advancedOpen ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
              Advanced source files
            </button>
            {advancedOpen && (
              <div className="grid grid-cols-1 gap-3 rounded-lg border border-hairline bg-canvas p-3 sm:grid-cols-2">
                {(
                  [
                    'config_file',
                    'weights_file',
                    'tokenizer_file',
                    'mimi_file',
                    'voices_file',
                  ] as const
                ).map((field) => (
                  <div key={field}>
                    <label className="mb-1 block text-xs text-muted">
                      {field}
                    </label>
                    <input
                      className="input font-mono"
                      value={
                        (manifest.source[field] as string | null | undefined) ??
                        ''
                      }
                      onChange={(e) =>
                        patch((m) => {
                          const v = e.target.value;
                          (m.source as Record<string, unknown>)[field] =
                            v === '' ? null : v;
                          return m;
                        })
                      }
                      placeholder="(optional)"
                    />
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Target */}
          <div className="space-y-3">
            <p className="label">Target</p>
            <div>
              <label className="mb-1 block text-xs text-muted">output_dir</label>
              <input
                className="input font-mono"
                value={manifest.target.output_dir}
                onChange={(e) =>
                  patch((m) => {
                    m.target.output_dir = e.target.value;
                    return m;
                  })
                }
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs text-muted">dtype</label>
                <select
                  className="input"
                  value={manifest.target.dtype}
                  onChange={(e) =>
                    patch((m) => {
                      m.target.dtype = e.target.value;
                      return m;
                    })
                  }
                >
                  {DTYPES.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs text-muted">
                  quantization
                </label>
                <select
                  className="input"
                  value={manifest.target.quantization ?? 'none'}
                  onChange={(e) =>
                    patch((m) => {
                      m.target.quantization =
                        e.target.value === 'none' ? null : e.target.value;
                      return m;
                    })
                  }
                >
                  {QUANTS.map((q) => (
                    <option key={q} value={q}>
                      {q}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* Validation */}
          <div className="space-y-3">
            <p className="label">Validation</p>
            <Toggle
              checked={manifest.validation.strict_load}
              onChange={(v) =>
                patch((m) => {
                  m.validation.strict_load = v;
                  return m;
                })
              }
              label="strict_load"
            />
            <Toggle
              checked={manifest.validation.parity.enabled}
              onChange={(v) =>
                patch((m) => {
                  m.validation.parity.enabled = v;
                  return m;
                })
              }
              label="parity"
            />
            {manifest.validation.parity.enabled && (
              <div className="grid grid-cols-2 gap-3 rounded-lg border border-hairline bg-canvas p-3">
                <div>
                  <label className="mb-1 block text-xs text-muted">
                    max_abs_error
                  </label>
                  <input
                    type="number"
                    step="any"
                    className="input nums font-mono"
                    value={manifest.validation.parity.tolerance.max_abs_error}
                    onChange={(e) =>
                      patch((m) => {
                        m.validation.parity.tolerance.max_abs_error =
                          Number(e.target.value);
                        return m;
                      })
                    }
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-muted">
                    cosine_similarity
                  </label>
                  <input
                    type="number"
                    step="any"
                    className="input nums font-mono"
                    value={
                      manifest.validation.parity.tolerance.cosine_similarity
                    }
                    onChange={(e) =>
                      patch((m) => {
                        m.validation.parity.tolerance.cosine_similarity =
                          Number(e.target.value);
                        return m;
                      })
                    }
                  />
                </div>
              </div>
            )}
            <Toggle
              checked={manifest.validation.smoke.enabled}
              onChange={(v) =>
                patch((m) => {
                  m.validation.smoke.enabled = v;
                  return m;
                })
              }
              label="smoke"
            />
            {manifest.validation.smoke.enabled && (
              <div className="pl-1">
                <Toggle
                  checked={manifest.validation.smoke.optional}
                  onChange={(v) =>
                    patch((m) => {
                      m.validation.smoke.optional = v;
                      return m;
                    })
                  }
                  label="smoke.optional"
                />
              </div>
            )}
          </div>

          {/* Command */}
          <div>
            <p className="label mb-2">Command</p>
            <select
              className="input font-mono"
              value={command}
              onChange={(e) => setCommand(e.target.value as Command)}
            >
              {COMMANDS.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </section>
      </div>

      {/* RIGHT: preview + actions */}
      <div className="space-y-4">
        <div className="card sticky top-4 flex max-h-[calc(100vh-2rem)] flex-col overflow-hidden">
          <div className="flex items-center justify-between border-b border-hairline px-4 py-3">
            <span className="label">manifest.json</span>
            {validation &&
              (validation.valid ? (
                <span className="inline-flex items-center gap-1 text-xs text-success">
                  <CheckCircle2 className="h-3.5 w-3.5" /> valid
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 text-xs text-danger">
                  <XCircle className="h-3.5 w-3.5" /> invalid
                </span>
              ))}
          </div>
          <pre className="console flex-1 overflow-auto px-4 py-3 text-muted">
            {jsonPreview}
          </pre>
          {validation?.valid === false && validation.error && (
            <div className="border-t border-danger/30 bg-danger/10 px-4 py-2 font-mono text-[11px] text-danger">
              {validation.error}
            </div>
          )}
          <div className="flex flex-wrap gap-2 border-t border-hairline px-4 py-3">
            <button
              className="btn-ghost"
              onClick={runValidate}
              disabled={validating || !online}
            >
              <ShieldCheck className="h-4 w-4" />
              {validating ? 'Validating…' : 'Validate'}
            </button>
            <button
              className="btn-primary"
              onClick={runCreate}
              disabled={submitDisabled}
              title={
                !online
                  ? 'Backend offline'
                  : validation?.valid === false
                    ? 'Fix validation errors first'
                    : undefined
              }
            >
              <Play className="h-4 w-4" />
              {submitting ? 'Starting…' : 'Start conversion'}
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
