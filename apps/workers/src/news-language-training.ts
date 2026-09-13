import {
  createTrainingLifecycle,
  publishTrainingNotification,
  safeTrainingDetail
} from './training-notifications';
import {
  assertTrainingAvailable,
  isTrainingDeferredError,
  postModelTrainingJson,
  trainingErrorDetail,
  trainingDeferredDetail
} from './training-http';

export type NewsLanguageTrainingResult = {
  run_id: string;
  model_version?: string | null;
  status: 'trained' | 'rejected' | 'skipped' | 'failed';
  detail: string;
  samples: number;
  train_samples: number;
  validation_samples: number;
  test_samples: number;
  metrics: Record<string, number>;
  artifact_path?: string | null;
  dataset_fingerprint?: string | null;
  research_only: true;
  execution_allowed: false;
};

const modelTrainingBase = (): string =>
  (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');

const boundedInteger = (
  name: string,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = Number.parseInt(process.env[name] ?? String(fallback), 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};

export const normalizeNewsLanguageTrainingForce = (
  value: unknown
): boolean => value === true;

export async function runNewsLanguageTraining(
  force: unknown = false
): Promise<NewsLanguageTrainingResult> {
  const forceTraining = normalizeNewsLanguageTrainingForce(force);
  const lifecycle = createTrainingLifecycle('news_language_training');
  const maximumSamples = boundedInteger(
    'NEWS_LANGUAGE_MAX_SAMPLES',
    10_000,
    200,
    100_000
  );
  const minimumSamples = boundedInteger(
    'NEWS_LANGUAGE_MIN_SAMPLES',
    300,
    100,
    maximumSamples
  );
  const minimumTrustedSamples = boundedInteger(
    'NEWS_LANGUAGE_MIN_TRUSTED_SAMPLES',
    200,
    100,
    maximumSamples
  );
  try {
    await assertTrainingAvailable(`${modelTrainingBase()}/health`);
  } catch (error) {
    if (!isTrainingDeferredError(error)) throw error;
    return {
      run_id: lifecycle.runId,
      status: 'skipped',
      detail: trainingDeferredDetail(error),
      samples: 0,
      train_samples: 0,
      validation_samples: 0,
      test_samples: 0,
      metrics: {},
      research_only: true,
      execution_allowed: false
    };
  }
  await publishTrainingNotification(lifecycle, 'started', {
    modelType: 'multilingual_news_understanding',
    architecture: 'hybrid_multilingual_minilm_char_word_v2',
    maximumSamples,
    minimumSamples,
    minimumTrustedSamples,
    split: 'chronological_available_time_holdout',
    evaluationLabels: 'independent_teacher_only',
    localSelfLabelsExcluded: true,
    sourceMetadataUsedAsFeature: false,
    researchOnly: true,
    executionAllowed: false
  });
  try {
    const response = await postModelTrainingJson<
      NewsLanguageTrainingResult | { detail?: unknown }
    >(
      `${modelTrainingBase()}/news-language/train`,
      {
        max_samples: maximumSamples,
        minimum_samples: minimumSamples,
        minimum_trusted_samples: minimumTrustedSamples,
        validation_fraction: 0.15,
        test_fraction: 0.15,
        max_features: boundedInteger(
          'NEWS_LANGUAGE_MAX_FEATURES',
          40_000,
          2_000,
          200_000
        ),
        seed: boundedInteger(
          'NEWS_LANGUAGE_SEED',
          42,
          0,
          2_147_483_647
        ),
        force: forceTraining
      },
      {
        timeoutMs: boundedInteger(
          'NEWS_LANGUAGE_TRAINING_TIMEOUT_SECONDS',
          1_800,
          60,
          7_200
        ) * 1_000,
        // This endpoint does not accept a stable caller-supplied run id, so
        // a lost response must be deferred instead of retried.
        idempotent: false,
        transportRetries: 0,
        waitForBusy: false
      }
    );
    if (
      response.statusCode < 200
      || response.statusCode >= 300
      || !response.body
      || !('status' in response.body)
    ) {
      throw new Error(
        `NEWS_LANGUAGE_TRAINING_HTTP_${response.statusCode}:${
          trainingErrorDetail(response.body)
        }`
      );
    }
    const result = response.body;
    const stage = result.status === 'failed'
      ? 'failed'
      : result.status === 'rejected'
        ? 'rejected'
        : 'completed';
    await publishTrainingNotification(lifecycle, stage, {
      modelType: 'multilingual_news_understanding',
      architecture: 'hybrid_multilingual_minilm_char_word_v2',
      resultStatus: result.status,
      modelVersion: result.model_version,
      samples: result.samples,
      trainSamples: result.train_samples,
      validationSamples: result.validation_samples,
      testSamples: result.test_samples,
      metrics: result.metrics,
      detail: result.detail,
      evaluationLabels: 'independent_teacher_only',
      localSelfLabelsExcluded: true,
      sourceMetadataUsedAsFeature: false,
      researchOnly: true,
      executionAllowed: false
    });
    return result;
  } catch (error) {
    if (isTrainingDeferredError(error)) {
      return {
        run_id: lifecycle.runId,
        status: 'skipped',
        detail: trainingDeferredDetail(error),
        samples: 0,
        train_samples: 0,
        validation_samples: 0,
        test_samples: 0,
        metrics: {},
        research_only: true,
        execution_allowed: false
      };
    }
    const detail = safeTrainingDetail(error);
    await publishTrainingNotification(lifecycle, 'failed', {
      modelType: 'multilingual_news_understanding',
      detail,
      evaluationLabels: 'independent_teacher_only',
      researchOnly: true,
      executionAllowed: false
    });
    return {
      run_id: lifecycle.runId,
      status: 'failed',
      detail,
      samples: 0,
      train_samples: 0,
      validation_samples: 0,
      test_samples: 0,
      metrics: {},
      research_only: true,
      execution_allowed: false
    };
  }
}
