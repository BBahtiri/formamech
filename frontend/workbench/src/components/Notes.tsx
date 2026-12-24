/** Reasons or warnings of a result, one line each; nothing when there are none. */
export function Notes({ items, label }: { items: string[]; label: string }) {
  if (!items.length) return null;
  return (
    <ul className="muted stack" style={{ margin: 0, paddingLeft: 18, gap: 4 }} aria-label={label}>
      {items.map((w) => (
        <li key={w}>{w}</li>
      ))}
    </ul>
  );
}
