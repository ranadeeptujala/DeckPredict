type Props = {
  title: string;
  probs: Record<string, number>;
};

export function ProbabilityList({ title, probs }: Props) {
  const rows = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  if (rows.length === 0) return null;

  return (
    <div className="prob-panel">
      <h3>{title}</h3>
      <ul>
        {rows.map(([card, p]) => (
          <li key={card}>
            <span className="card-code">{card}</span>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{ width: `${Math.min(100, p * 100)}%` }}
              />
            </div>
            <span className="pct">{(p * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}