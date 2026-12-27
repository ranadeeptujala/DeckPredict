const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

export type HealthResponse = {
  status: string;
  card_model_loaded?: boolean;
  next_card_model_loaded?: boolean;
};

export type CardPredictResponse = {
  predicted_class: number;
  predicted_card: string;
  rank: string;
  suit: string;
  top_probabilities: Record<string, number>;
};

export type NextCardResponse = {
  predicted_next_card: string;
  remaining_in_deck: number;
  top_probabilities: Record<string, number>;
  mode: string;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail =
      typeof body.detail === "string"
        ? body.detail
        : res.statusText || "Request failed";
    throw new Error(detail);
  }
  return body as T;
}

export function fetchHealth() {
  return request<HealthResponse>("/health");
}

export function predictCard(rank: string, suit: string) {
  return request<CardPredictResponse>("/predict/card", {
    method: "POST",
    body: JSON.stringify({ rank, suit }),
  });
}

export function predictNextCard(history: string[]) {
  return request<NextCardResponse>("/predict/card/next", {
    method: "POST",
    body: JSON.stringify({ history }),
  });
}