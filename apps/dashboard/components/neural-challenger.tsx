import type { ModelVersion, TrainingRun } from '../lib/api';
import {
  isNeuralChallenger,
  neuralChallengerName,
  recordedEpochCurves,
  type NeuralIdentity
} from '../lib/neural-challenger';

export function NeuralChallengerBadge({
  model,
  compact = false
}: {
  model: NeuralIdentity | null | undefined;
  compact?: boolean;
}): React.ReactElement | null {
  if (!isNeuralChallenger(model)) return null;
  return (
    <span
      className={`neural-challenger-badge${compact ? ' is-compact' : ''}`}
      title="This model is evaluated independently in research shadow and cannot execute orders."
    >
      {compact ? 'NEURAL · SHADOW' : 'Neural Challenger / RESEARCH SHADOW — NO EXECUTION'}
    </span>
  );
}

const number = (value: number): string =>
  new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 }).format(value);

function EpochCurve({ name, values, colorIndex }: { name: string; values: number[]; colorIndex: number }): React.ReactElement {
  const width = 260;
  const height = 64;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const range = high - low || 1;
  const denominator = Math.max(1, values.length - 1);
  const points = values.map((value, index) =>
    `${(index / denominator) * width},${height - ((value - low) / range) * (height - 8) - 4}`
  ).join(' ');
  return <div className="neural-epoch-curve">
    <div><code>{name}</code><span>{values.length} epochs · {number(values[0]!)} → {number(values.at(-1)!)}</span></div>
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${name} recorded epoch curve`}>
      <polyline className={`neural-epoch-line neural-epoch-line-${colorIndex % 4}`} points={points} />
    </svg>
  </div>;
}

export function NeuralChallengerDetails({
  model
}: {
  model: ModelVersion | TrainingRun | null | undefined;
}): React.ReactElement | null {
  if (!model || !isNeuralChallenger(model)) return null;
  const calibration = Object.entries(model.calibrationMetrics ?? {});
  const hyperparameters = Object.entries(model.hyperparameters ?? {});
  const inputContract = Object.entries(model.inputContract ?? {});
  const epochCurves = recordedEpochCurves(model.epochCurves);

  return (
    <aside className="neural-challenger-card" aria-label="Neural challenger telemetry">
      <div className="neural-challenger-head">
        <div>
          <small>Independent challenger lane</small>
          <strong>{neuralChallengerName(model)}</strong>
        </div>
        <NeuralChallengerBadge model={model} />
      </div>
      <div className="neural-challenger-facts">
        {model.algorithm ? <span><small>Algorithm</small><b>{model.algorithm}</b></span> : null}
        {model.architecture ? <span><small>Architecture</small><b>{model.architecture}</b></span> : null}
        {typeof model.sequenceLength === 'number' ? <span><small>Sequence length</small><b>{number(model.sequenceLength)} bars</b></span> : null}
        {typeof model.parameterCount === 'number' ? <span><small>Parameters</small><b>{number(model.parameterCount)}</b></span> : null}
        {typeof model.seed === 'number' ? <span><small>Seed</small><b>{number(model.seed)}</b></span> : null}
        {typeof model.inferenceLatencyMs === 'number' ? <span><small>Inference latency</small><b>{number(model.inferenceLatencyMs)} ms</b></span> : null}
        {model.stage ? <span><small>Stage</small><b>{model.stage}</b></span> : null}
      </div>
      {inputContract.length ? (
        <div className="neural-challenger-telemetry">
          <small>Input contract (recorded only)</small>
          <div>{inputContract.map(([key, value]) => <code key={key}>{key}: {Array.isArray(value) ? value.join(' × ') : String(value)}</code>)}</div>
        </div>
      ) : null}
      {epochCurves.length ? (
        <div className="neural-epoch-curves">
          <small>Recorded training curves</small>
          <div>{epochCurves.map(([name, values], index) => <EpochCurve key={name} name={name} values={values} colorIndex={index} />)}</div>
        </div>
      ) : null}
      {calibration.length ? (
        <div className="neural-challenger-telemetry">
          <small>Calibration (recorded only)</small>
          <div>{calibration.map(([key, value]) => <code key={key}>{key}: {number(value)}</code>)}</div>
        </div>
      ) : null}
      {hyperparameters.length ? (
        <div className="neural-challenger-telemetry">
          <small>Hyperparameters (recorded only)</small>
          <div>{hyperparameters.map(([key, value]) => <code key={key}>{key}: {String(value)}</code>)}</div>
        </div>
      ) : null}
      <p>Outputs are collected for paired out-of-sample comparison. This lane has no order-execution permission.</p>
    </aside>
  );
}
