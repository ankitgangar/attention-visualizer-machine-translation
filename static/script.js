const form = document.getElementById('form');
const status = document.getElementById('status');
const heatmap = document.getElementById('heatmap');
const translation = document.getElementById('translation');
function cell(row, tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  row.appendChild(element);
  return element;
}
form.addEventListener('submit', async event => {
  event.preventDefault();
  const button = form.querySelector('button');
  button.disabled = true;
  status.textContent = 'Translating…';
  heatmap.replaceChildren();
  translation.textContent = '—';
  try {
    const response = await fetch('/api/translate', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({sentence:document.getElementById('sentence').value})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Translation failed');
    translation.textContent = data.translation || '(No output tokens generated)';
    const table = document.createElement('table');
    const head = table.insertRow();
    cell(head, 'th', 'French ↓ / English →');
    data.source_tokens.forEach(token => cell(head, 'th', token));
    data.attention.forEach((weights, i) => {
      const row = table.insertRow();
      cell(row, 'th', data.target_tokens[i]);
      weights.forEach((weight, j) => {
        const td = cell(row, 'td', weight.toFixed(3));
        td.style.backgroundColor = `hsl(215 80% ${98-70*weight}%)`;
        td.style.color = weight > .55 ? 'white' : '#172033';
        td.title = `${data.target_tokens[i]} → ${data.source_tokens[j]}: ${weight.toFixed(6)}`;
      });
    });
    heatmap.appendChild(table);
    status.textContent = data.unknown_tokens.length ? 'Unknown input tokens: ' + data.unknown_tokens.join(', ') : 'Translation complete.';
  } catch (error) { status.textContent = error.message; }
  finally { button.disabled = false; }
});
