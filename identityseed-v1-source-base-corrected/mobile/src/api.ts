export const API_URL = (process.env.EXPO_PUBLIC_API_URL || "").replace(/\/$/, "");
const API_TOKEN = process.env.EXPO_PUBLIC_IDENTITY_TOKEN || "";

export type ReferenceAngle =
  | "front"
  | "three_quarter_left"
  | "three_quarter_right"
  | "left_profile"
  | "right_profile";

export type ReferencePhoto = {
  angle: ReferenceAngle;
  uri: string;
  fileName?: string | null;
  mimeType?: string | null;
};

export type UniversalReferencePhoto = {
  uri: string;
  label: string;
  fileName?: string | null;
  mimeType?: string | null;
};

export type IdentityProject = {
  id: string;
  name: string;
  created_at: number;
  references: Array<{ angle: ReferenceAngle; filename: string; content_type: string }>;
};

export type UniversalReferenceSet = {
  id: string;
  name: string;
  created_at: number;
  references: Array<{ index: number; label: string; filename: string; content_type: string }>;
};

export type IdentityStatus = {
  ready: boolean;
  reason?: string;
  dataset_ready?: boolean;
  dataset_reason?: string;
  universal_ready?: boolean;
  universal_reason?: string;
  missing?: string[];
  required_reference_slots?: ReferenceAngle[];
  max_candidates?: number;
  max_dataset_images?: number;
  max_universal_references?: number;
  face_scorer?: string;
  face_scorer_warning?: string;
  api_token_required?: boolean;
};

export type GenerationCandidate = {
  id: string;
  prompt_id: string;
  filename: string;
  subfolder: string;
  image_type: string;
  seed: number;
  similarity_score: number | null;
  score_reason: string | null;
  rank: number | null;
  dataset_filename: string | null;
  caption: string | null;
  image_url: string;
};

export type GenerationStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export type GenerationJob = {
  id: string;
  project_id: string;
  kind: "generation" | "dataset" | "universal";
  dataset_id: string | null;
  reference_set_id: string | null;
  prompt: string;
  requested_angle: ReferenceAngle;
  identity_strength: number;
  width: number;
  height: number;
  base_seed: number;
  seeds: number[];
  candidate_count: number;
  status: GenerationStatus;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  completed_candidates: number;
  current_prompt_id: string | null;
  cancel_requested: boolean;
  face_scorer: string;
  face_scorer_detail: string | null;
  dataset_variations: Array<{
    requested_angle: ReferenceAngle;
    prompt: string;
    caption: string;
  }>;
  candidates: GenerationCandidate[];
  error: string | null;
};

function authHeaders(): Record<string, string> {
  return API_TOKEN ? { "X-Identity-Token": API_TOKEN } : {};
}

function ensureServerConfigured() {
  if (!API_URL) {
    throw new Error("Укажи EXPO_PUBLIC_API_URL в mobile/.env — это адрес ПК.");
  }
}

async function parseResponse<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : `Ошибка сервера ${response.status}`;
    throw new Error(detail);
  }
  return payload as T;
}

export function protectedImageSource(uri: string) {
  return { uri, headers: authHeaders() };
}

export function isGenerationFinished(status: GenerationStatus) {
  return status === "completed" || status === "failed" || status === "cancelled";
}

export async function getIdentityStatus(): Promise<IdentityStatus> {
  ensureServerConfigured();
  return parseResponse<IdentityStatus>(
    await fetch(`${API_URL}/identity/status`, { headers: authHeaders() }),
  );
}

export async function createIdentityProject(
  name: string,
  references: ReferencePhoto[],
): Promise<IdentityProject> {
  ensureServerConfigured();
  if (references.length !== 5) {
    throw new Error("Добавь все пять ракурсов лица перед продолжением.");
  }
  const form = new FormData();
  form.append("name", name || "Character");
  form.append("angles", JSON.stringify(references.map((reference) => reference.angle)));
  references.forEach((reference, index) => {
    form.append(
      "references",
      {
        uri: reference.uri,
        name: reference.fileName || `reference-${index}.jpg`,
        type: reference.mimeType || "image/jpeg",
      } as never,
    );
  });
  return parseResponse<IdentityProject>(
    await fetch(`${API_URL}/identity/projects`, {
      method: "POST",
      headers: authHeaders(),
      body: form,
    }),
  );
}

export async function createUniversalReferenceSet(
  name: string,
  references: UniversalReferencePhoto[],
): Promise<UniversalReferenceSet> {
  ensureServerConfigured();
  if (references.length < 1 || references.length > 10) {
    throw new Error("Добавь от одного до десяти референсов.");
  }
  if (references.some((reference) => !reference.label.trim())) {
    throw new Error("Укажи роль для каждого референса: лицо, одежда, логотип, товар и т. п.");
  }
  const form = new FormData();
  form.append("name", name || "Reference project");
  form.append("labels", JSON.stringify(references.map((reference) => reference.label.trim())));
  references.forEach((reference, index) => {
    form.append(
      "references",
      {
        uri: reference.uri,
        name: reference.fileName || `reference-${index + 1}.jpg`,
        type: reference.mimeType || "image/jpeg",
      } as never,
    );
  });
  return parseResponse<UniversalReferenceSet>(
    await fetch(`${API_URL}/identity/reference-sets`, {
      method: "POST",
      headers: authHeaders(),
      body: form,
    }),
  );
}

export async function startIdentityGeneration(input: {
  projectId: string;
  prompt: string;
  requestedAngle: ReferenceAngle;
  identityStrength: number;
  width: number;
  height: number;
  seed: number;
  candidateCount: number;
}): Promise<GenerationJob> {
  ensureServerConfigured();
  return parseResponse<GenerationJob>(
    await fetch(`${API_URL}/identity/generations`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        project_id: input.projectId,
        prompt: input.prompt,
        requested_angle: input.requestedAngle,
        identity_strength: input.identityStrength,
        width: input.width,
        height: input.height,
        seed: input.seed,
        candidate_count: input.candidateCount,
      }),
    }),
  );
}

export async function startIdentityDataset(input: {
  projectId: string;
  prompt: string;
  identityStrength: number;
  width: number;
  height: number;
  seed: number;
  imageCount: number;
}): Promise<GenerationJob> {
  ensureServerConfigured();
  return parseResponse<GenerationJob>(
    await fetch(`${API_URL}/identity/datasets`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        project_id: input.projectId,
        prompt: input.prompt,
        identity_strength: input.identityStrength,
        width: input.width,
        height: input.height,
        seed: input.seed,
        image_count: input.imageCount,
      }),
    }),
  );
}

export async function startUniversalGeneration(input: {
  referenceSetId: string;
  prompt: string;
  width: number;
  height: number;
  seed: number;
  candidateCount: number;
}): Promise<GenerationJob> {
  ensureServerConfigured();
  return parseResponse<GenerationJob>(
    await fetch(`${API_URL}/identity/reference-generations`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        reference_set_id: input.referenceSetId,
        prompt: input.prompt,
        width: input.width,
        height: input.height,
        seed: input.seed,
        candidate_count: input.candidateCount,
      }),
    }),
  );
}

export async function getIdentityGeneration(jobId: string): Promise<GenerationJob> {
  ensureServerConfigured();
  return parseResponse<GenerationJob>(
    await fetch(`${API_URL}/identity/generations/${jobId}`, { headers: authHeaders() }),
  );
}

export async function cancelIdentityGeneration(jobId: string): Promise<GenerationJob> {
  ensureServerConfigured();
  return parseResponse<GenerationJob>(
    await fetch(`${API_URL}/identity/generations/${jobId}/cancel`, {
      method: "POST",
      headers: authHeaders(),
    }),
  );
}
