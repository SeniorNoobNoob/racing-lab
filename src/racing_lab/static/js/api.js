/* Talks to the local server. Every failure becomes an Error with a message made for people. */

async function answer(response) {
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? "The server could not answer.");
  return data;
}

export async function get(path) {
  return answer(await fetch(path));
}

export async function post(path, body = {}) {
  const headers = { "Content-Type": "application/json", "X-Racing-Lab": "1" };
  return answer(await fetch(path, { method: "POST", headers, body: JSON.stringify(body) }));
}

/** Follow the live stream. The browser reconnects by itself; every connection starts with a full snapshot. */
export function listen(onMessage, onConnection) {
  const stream = new EventSource("/api/events");
  stream.onopen = () => onConnection(true);
  stream.onerror = () => onConnection(false);
  stream.onmessage = (event) => onMessage(JSON.parse(event.data));
}
