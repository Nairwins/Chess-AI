from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Literal
import chess
import chess.engine
import random
import uuid
import json
import os

app = FastAPI(title="Chess AI API", version="1.0.0")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # or ["null"] if opening HTML as a local file
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory game store: game_id -> {"board": chess.Board, "ai_role": "white"/"black"}
GAMES: dict[str, dict] = {}


# ─── Schemas ────────────────────────────────────────────────────────────────

class NewGameRequest(BaseModel):
    role: Literal["white", "black", "random"] = "random"
    game_id: Optional[str] = None

class NewGameResponse(BaseModel):
    game_id: str
    ai_role: Literal["white", "black"]
    fen: str
    ai_move: Optional[str] = None

class PlayRequest(BaseModel):
    game_id: str
    player_move: str
    difficulty: int = Field(default=3, ge=1, le=5)

class PlayResponse(BaseModel):
    move: str
    status: Literal["ongoing", "check", "checkmate", "stalemate"]
    fen: str


# ─── AI Logic ────────────────────────────────────────────────────────────────

# Piece values for evaluation
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

def evaluate_board(board: chess.Board) -> int:
    """Simple material + positional evaluation."""
    if board.is_checkmate():
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for piece_type in PIECE_VALUES:
        score += len(board.pieces(piece_type, chess.WHITE)) * PIECE_VALUES[piece_type]
        score -= len(board.pieces(piece_type, chess.BLACK)) * PIECE_VALUES[piece_type]

    # Small mobility bonus
    if board.turn == chess.WHITE:
        score += len(list(board.legal_moves)) * 5
    else:
        score -= len(list(board.legal_moves)) * 5

    return score


def minimax(board: chess.Board, depth: int, alpha: int, beta: int, maximizing: bool) -> int:
    if depth == 0 or board.is_game_over():
        return evaluate_board(board)

    if maximizing:
        max_eval = -float("inf")
        for move in board.legal_moves:
            board.push(move)
            eval_ = minimax(board, depth - 1, alpha, beta, False)
            board.pop()
            max_eval = max(max_eval, eval_)
            alpha = max(alpha, eval_)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float("inf")
        for move in board.legal_moves:
            board.push(move)
            eval_ = minimax(board, depth - 1, alpha, beta, True)
            board.pop()
            min_eval = min(min_eval, eval_)
            beta = min(beta, eval_)
            if beta <= alpha:
                break
        return min_eval


def get_ai_move(board: chess.Board, difficulty: int, ai_color: chess.Color) -> chess.Move:
    """
    difficulty 1-2: random legal move
    difficulty 3:   depth 2 minimax
    difficulty 4:   depth 3 minimax
    difficulty 5:   depth 4 minimax
    """
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("No legal moves available")

    if difficulty <= 2:
        # Add some randomness even at low difficulty
        if difficulty == 1:
            return random.choice(legal_moves)
        # difficulty 2: pick best of 3 random
        candidates = random.sample(legal_moves, min(3, len(legal_moves)))
        depth = 1
    else:
        candidates = legal_moves
        depth = {3: 2, 4: 3, 5: 4}[difficulty]

    maximizing_ai = (ai_color == chess.WHITE)
    best_move = None
    best_score = -float("inf") if maximizing_ai else float("inf")

    for move in candidates:
        board.push(move)
        score = minimax(board, depth - 1, -float("inf"), float("inf"), not maximizing_ai)
        board.pop()

        if maximizing_ai and score > best_score:
            best_score = score
            best_move = move
        elif not maximizing_ai and score < best_score:
            best_score = score
            best_move = move

    return best_move or random.choice(legal_moves)


def get_game_status(board: chess.Board) -> str:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_check():
        return "check"
    return "ongoing"


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.post("/game", response_model=NewGameResponse)
def create_game(req: NewGameRequest):
    # Handle game_id
    if req.game_id:
        if req.game_id in GAMES:
            raise HTTPException(status_code=409, detail=f"Game '{req.game_id}' already exists.")
        game_id = req.game_id
    else:
        game_id = uuid.uuid4().hex[:8]
        while game_id in GAMES:
            game_id = uuid.uuid4().hex[:8]

    # Resolve AI color
    if req.role == "random":
        ai_role_str = random.choice(["white", "black"])
    else:
        ai_role_str = req.role

    ai_color = chess.WHITE if ai_role_str == "white" else chess.BLACK
    board = chess.Board()

    GAMES[game_id] = {"board": board, "ai_color": ai_color}

    ai_move_uci = None

    # If AI is white, it moves first
    if ai_color == chess.WHITE:
        move = get_ai_move(board, difficulty=3, ai_color=ai_color)
        board.push(move)
        ai_move_uci = move.uci()

    return NewGameResponse(
        game_id=game_id,
        ai_role=ai_role_str,
        fen=board.fen(),
        ai_move=ai_move_uci,
    )


@app.post("/play", response_model=PlayResponse)
def play_move(req: PlayRequest):
    if req.game_id not in GAMES:
        raise HTTPException(status_code=404, detail=f"Game '{req.game_id}' not found.")

    game = GAMES[req.game_id]
    board: chess.Board = game["board"]
    ai_color: chess.Color = game["ai_color"]

    if board.is_game_over():
        raise HTTPException(status_code=400, detail="Game is already over.")

    # Validate and apply player move
    try:
        player_move = chess.Move.from_uci(req.player_move)
    except ValueError:
        raise HTTPException(status_code=422, detail=f"Invalid move format: '{req.player_move}'. Use UCI format like 'e2e4'.")

    if player_move not in board.legal_moves:
        raise HTTPException(status_code=422, detail=f"Illegal move: '{req.player_move}'.")

    board.push(player_move)

    # Check if game ended after player's move
    if board.is_game_over():
        status = get_game_status(board)
        # Return a placeholder AI move since game is over
        return PlayResponse(move="", status=status, fen=board.fen())

    # AI responds
    ai_move = get_ai_move(board, difficulty=req.difficulty, ai_color=ai_color)
    board.push(ai_move)

    status = get_game_status(board)

    return PlayResponse(
        move=ai_move.uci(),
        status=status,
        fen=board.fen(),
    )


@app.get("/game/{game_id}")
def get_game(game_id: str):
    """Get current game state."""
    if game_id not in GAMES:
        raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found.")
    game = GAMES[game_id]
    board = game["board"]
    ai_color = game["ai_color"]
    return {
        "game_id": game_id,
        "ai_role": "white" if ai_color == chess.WHITE else "black",
        "fen": board.fen(),
        "status": get_game_status(board),
        "move_count": board.fullmove_number,
    }


@app.delete("/game/{game_id}")
def delete_game(game_id: str):
    """Delete a game."""
    if game_id not in GAMES:
        raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found.")
    del GAMES[game_id]
    return {"message": f"Game '{game_id}' deleted."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)