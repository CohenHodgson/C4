(() => {
  const ROWS = 6;
  const COLS = 7;
  const $ = id => document.getElementById(id);
  let game = null;
  let busy = false;
  let errorMessage = null;
  let deviceName = 'server';
  const columnButtons = [];
  const cells = [];

  const playerName = player => player === 1 ? 'Red' : 'Yellow';
  const dotHtml = player => `<span class="dot" style="background:var(--p${player})"></span>`;

  async function api(path, body) {
    const options = body === undefined ? {} : {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    };
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'The server request failed.');
    return data;
  }

  function buildBoard() {
    for (let col = 0; col < COLS; col++) {
      const button = document.createElement('button');
      button.className = 'col';
      button.type = 'button';
      button.setAttribute('aria-label', `Drop in column ${col + 1}`);
      button.addEventListener('click', () => playColumn(col));
      cells[col] = [];
      for (let row = 0; row < ROWS; row++) {
        const cell = document.createElement('span');
        cell.className = 'cell';
        button.appendChild(cell);
        cells[col][row] = cell;
      }
      $('board').appendChild(button);
      columnButtons[col] = button;
      $('qrow').appendChild(document.createElement('span'));
    }
  }

  function statusHtml() {
    if (!game) return 'Starting game…';
    if (game.game_over && game.winner) {
      const winner = game.winner;
      const text = game.mode === 'ai'
        ? (winner === game.human_player ? 'You win!' : 'The AI wins.')
        : `${playerName(winner)} wins!`;
      return dotHtml(winner) + text;
    }
    if (game.game_over) return 'Draw.';
    if (game.mode === 'ai') {
      return dotHtml(game.turn) + (game.turn === game.human_player ? 'Your turn' : 'The AI is thinking…');
    }
    return dotHtml(game.turn) + `${playerName(game.turn)}’s turn`;
  }

  function render() {
    if (!game) return;
    const winning = new Set((game.winning_cells || []).map(([r, c]) => `${r},${c}`));
    for (let col = 0; col < COLS; col++) {
      columnButtons[col].disabled = busy || game.game_over || game.board[0][col] !== 0 ||
        (game.mode === 'ai' && game.turn !== game.human_player);
      for (let row = 0; row < ROWS; row++) {
        const cell = cells[col][row];
        cell.className = 'cell';
        if (game.board[row][col]) cell.classList.add('p' + game.board[row][col]);
        if (game.last_move && game.last_move[0] === row && game.last_move[1] === col) cell.classList.add('last');
        if (winning.has(`${row},${col}`)) cell.classList.add('win');
      }
    }
    if (errorMessage) $('status').textContent = errorMessage;
    else $('status').innerHTML = statusHtml();
    const showQ = game.mode === 'ai' && Array.isArray(game.q_values);
    $('qrow').hidden = !showQ;
    $('qcap').hidden = !showQ;
    if (showQ) {
      [...$('qrow').children].forEach((span, col) => {
        const value = game.q_values[col];
        span.textContent = value === null ? '–' : Number(value).toFixed(2);
      });
    }
    $('model').textContent = game.model_name
      ? `AI model: loaded (${game.model_name}) on ${deviceName}.`
      : 'AI model: not loaded. Upload a trained .pth model to play against it.';
  }

  async function newGame() {
    busy = true;
    render();
    try {
      game = await api('/api/new-game', {
        mode: $('mode').value,
        human_player: Number($('side').value),
        first: Number($('first').value),
      });
      errorMessage = null;
      $('sideLabel').hidden = $('mode').value !== 'ai';
      render();
    } catch (error) {
      errorMessage = error.message;
    } finally {
      busy = false;
      render();
    }
  }

  async function playColumn(col) {
    if (!game || busy || game.game_over) return;
    busy = true;
    render();
    try {
      game = await api('/api/move', { game_id: game.game_id, column: col });
      errorMessage = null;
      render();
    } catch (error) {
      errorMessage = error.message;
    } finally {
      busy = false;
      render();
    }
  }

  async function uploadModel(file) {
    if (!file) return;
    busy = true;
    $('status').textContent = 'Uploading and loading model…';
    render();
    try {
      const form = new FormData();
      form.append('model', file);
      const response = await fetch('/api/model', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not load model.');
      errorMessage = null;
      $('mode').value = 'ai';
      await newGame();
      $('status').textContent = `Loaded ${data.model_name}.`;
    } catch (error) {
      errorMessage = error.message;
    } finally {
      busy = false;
      render();
    }
  }

  $('file').addEventListener('change', event => uploadModel(event.target.files[0]));
  $('new').addEventListener('click', newGame);
  ['mode', 'side', 'first'].forEach(id => $(id).addEventListener('change', newGame));
  document.addEventListener('keydown', event => {
    if (['SELECT', 'INPUT'].includes(event.target.tagName) || event.ctrlKey || event.metaKey || event.altKey) return;
    const n = Number.parseInt(event.key, 10);
    if (n >= 1 && n <= COLS) playColumn(n - 1);
  });

  api('/api/status').then(data => {
    deviceName = data.device || 'server';
    if (data.model_loaded) {
      $('model').textContent = `AI model: loaded (${data.model_name}) on ${deviceName}.`;
    }
  }).catch(error => { $('status').textContent = error.message; });
  buildBoard();
  newGame();
})();
