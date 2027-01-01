function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function isBinaryInteger(value) {
  return isFiniteNumber(value) && Number.isInteger(value) && (value === 0 || value === 1);
}

/**
 * Derive task scoring metadata from `tasks/<slug>/validation/ci-cases.json`.
 * Matches `.github/scripts/check_pr_hygiene.py` and `task_ci.py`:
 * - `reward_type` of `"float"` or `"rubric"` marks a continuous [0, 1] task.
 * - Any case carrying a numeric `reward_tolerance` or non-binary finite
 *   `expected_reward` also marks a continuous task.
 */
export function extractTaskScoring(manifest) {
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    return { rewardType: 'binary', oracleExpectedReward: null };
  }

  const declared = typeof manifest.reward_type === 'string'
    ? manifest.reward_type.trim().toLowerCase()
    : 'binary';
  const cases = Array.isArray(manifest.cases) ? manifest.cases : [];

  const hasContinuousCase = cases.some((entry) => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return false;
    if (isFiniteNumber(entry.reward_tolerance)) return true;
    if (entry.expected_reward !== undefined && isFiniteNumber(entry.expected_reward)) {
      return !isBinaryInteger(entry.expected_reward);
    }
    return false;
  });

  const isContinuous = declared === 'float' || declared === 'rubric' || hasContinuousCase;
  if (!isContinuous) {
    return { rewardType: 'binary', oracleExpectedReward: null };
  }

  let oracleExpectedReward = null;
  if (
    isFiniteNumber(manifest.oracle_expected_reward)
    && manifest.oracle_expected_reward > 0
    && manifest.oracle_expected_reward <= 1
  ) {
    oracleExpectedReward = manifest.oracle_expected_reward;
  } else {
    const oracleCase = cases.find(
      (entry) => entry && typeof entry === 'object' && entry.name === 'oracle',
    );
    if (
      oracleCase
      && isFiniteNumber(oracleCase.expected_reward)
      && oracleCase.expected_reward > 0
      && oracleCase.expected_reward <= 1
    ) {
      oracleExpectedReward = oracleCase.expected_reward;
    }
  }

  return {
    rewardType: 'float',
    oracleExpectedReward,
  };
}
