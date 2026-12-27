import { useCallback, useEffect, useState, type FormEvent } from "react";
import {
  fetchHealth,
  predictCard,
  predictNextCard,
  type CardPredictResponse,
  type HealthResponse,
  type NextCardResponse,
} from "./api";
import { ProbabilityList } from "./ProbabilityList";
import "./App.css";

const RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"] as const;
const SUITS = [
  { id: "hearts", label: "Hearts", symbol: "♥", red: true },
  { id: "diamonds", label: "Diamonds", symbol: "♦", red: true },
  { id: "clubs", label: "Clubs", symbol: "♣", red: false },
  { id: "spades", label: "Spades", symbol: "♠", red: false },
] as const;

type Tab = "card" | "next";

function parseHistory(raw: string): string[] {
  return raw
    .split(/[\s,]+/)
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
}

export default function App() {
  const [tab, setTab] = useState<Tab>("card");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);

  const [rank, setRank] = useState<string>("7");
  const [suit, setSuit] = useState<string>("hearts");
  const [cardResult, setCardResult] = useState<CardPredictResponse | null>(null);
  const [cardLoading, setCardLoading] = useState(false);
  const [cardErr, setCardErr] = useState<string | null>(null);

  const [historyRaw, setHistoryRaw] = useState("7H, AS, 10D");
  const [history, setHistory] = useState<string[]>(() => parseHistory("7H, AS, 10D"));
  const [nextResult, setNextResult] = useState<NextCardResponse | null>(null);
  const [nextLoading, setNextLoading] = useState(false);
  const [nextErr, setNextErr] = useState<string | null>(null);

  const loadHealth = useCallback(async () => {
    try {
      setHealthErr(null);
      setHealth(await fetchHealth());
    } catch (e) {
      setHealth(null);
      setHealthErr(e instanceof Error ? e.message : "API unreachable");
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  async function onPredictCard(e: FormEvent) {
    e.preventDefault();
    setCardLoading(true);
    setCardErr(null);
    setCardResult(null);
    try {
      setCardResult(await predictCard(rank, suit));
    } catch (err) {
      setCardErr(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setCardLoading(false);
    }
  }

  function syncHistoryFromRaw(raw: string) {
    setHistoryRaw(raw);
    setHistory(parseHistory(raw));
  }

  function addChip(code: string) {
    const next = [...history, code.toUpperCase()];
    setHistory(next);
    setHistoryRaw(next.join(", "));
  }

  function clearHistory() {
    setHistory([]);
    setHistoryRaw("");
    setNextResult(null);
  }

  async function onPredictNext(e: FormEvent) {
    e.preventDefault();
    setNextLoading(true);
    setNextErr(null);
    setNextResult(null);
    try {
      setNextResult(await predictNextCard(history));
    } catch (err) {
      setNextErr(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setNextLoading(false);
    }
  }

  return (
    <div className="layout">
      <header className="hero">
        <p className="eyebrow">DeckPredict</p>
        <h1>Poker-night card toy</h1>
        <p className="subtitle">
          Fun ML demo — not real odds. Start the API with{" "}
          <code>python run_server.py</code>.
        </p>
        <div className="health">
          {healthErr ? (
            <span className="badge bad">{healthErr}</span>
          ) : health ? (
            <>
              <span className="badge ok">API {health.status}</span>
              <span className={`badge ${health.card_model_loaded ? "ok" : "warn"}`}>
                Card model {health.card_model_loaded ? "on" : "off"}
              </span>
              <span className={`badge ${health.next_card_model_loaded ? "ok" : "warn"}`}>
                Next model {health.next_card_model_loaded ? "on" : "off"}
              </span>
            </>
          ) : (
            <span className="badge">Checking API…</span>
          )}
          <button type="button" className="ghost" onClick={() => void loadHealth()}>
            Refresh
          </button>
        </div>
      </header>

      <nav className="tabs">
        <button
          type="button"
          className={tab === "card" ? "active" : ""}
          onClick={() => setTab("card")}
        >
          Name a card
        </button>
        <button
          type="button"
          className={tab === "next" ? "active" : ""}
          onClick={() => setTab("next")}
        >
          What&apos;s next?
        </button>
      </nav>

      <main className="panel">
        {tab === "card" && (
          <form onSubmit={(e) => void onPredictCard(e)} className="form-grid">
            <div>
              <label htmlFor="rank">Rank</label>
              <select
                id="rank"
                value={rank}
                onChange={(e) => setRank(e.target.value)}
              >
                {RANKS.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>
            <div className="suit-row">
              <span className="label">Suit</span>
              <div className="suit-buttons">
                {SUITS.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    className={`suit ${suit === s.id ? "picked" : ""} ${s.red ? "red" : ""}`}
                    onClick={() => setSuit(s.id)}
                  >
                    <span aria-hidden>{s.symbol}</span> {s.label}
                  </button>
                ))}
              </div>
            </div>
            <button type="submit" className="primary" disabled={cardLoading}>
              {cardLoading ? "Predicting…" : "Predict card"}
            </button>
            {cardErr && <p className="error">{cardErr}</p>}
            {cardResult && (
              <div className="result">
                <p className="big-card">{cardResult.predicted_card}</p>
                <p className="muted">
                  Input: {cardResult.rank} of {cardResult.suit}
                </p>
                <ProbabilityList
                  title="Top guesses"
                  probs={cardResult.top_probabilities}
                />
              </div>
            )}
          </form>
        )}

        {tab === "next" && (
          <form onSubmit={(e) => void onPredictNext(e)} className="form-stack">
            <div>
              <label htmlFor="history">Cards already dealt</label>
              <input
                id="history"
                type="text"
                value={historyRaw}
                onChange={(e) => syncHistoryFromRaw(e.target.value)}
                placeholder="7H, AS, 10D"
              />
              <p className="hint">Codes like 7H, AS, 10D (comma or space separated)</p>
            </div>
            <div className="chips">
              {history.map((c) => (
                <span key={c} className="chip">
                  {c}
                </span>
              ))}
              {history.length === 0 && <span className="muted">No cards yet</span>}
            </div>
            <div className="quick-add">
              <span className="label">Quick add</span>
              {["AH", "KC", "10S", "2D"].map((c) => (
                <button key={c} type="button" className="ghost" onClick={() => addChip(c)}>
                  +{c}
                </button>
              ))}
              <button type="button" className="ghost" onClick={clearHistory}>
                Clear
              </button>
            </div>
            <button type="submit" className="primary" disabled={nextLoading}>
              {nextLoading ? "Thinking…" : "Predict next card"}
            </button>
            {nextErr && <p className="error">{nextErr}</p>}
            {nextResult && (
              <div className="result">
                <p className="big-card">{nextResult.predicted_next_card}</p>
                <p className="muted">
                  {nextResult.remaining_in_deck} cards left · mode: {nextResult.mode}
                </p>
                <ProbabilityList
                  title="Top guesses"
                  probs={nextResult.top_probabilities}
                />
              </div>
            )}
          </form>
        )}
      </main>

      <footer className="footer">
        <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">
          OpenAPI docs
        </a>
      </footer>
    </div>
  );
}