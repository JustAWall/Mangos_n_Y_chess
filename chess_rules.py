"""
Часть проверки легальности хода по двум позициям: до, и после.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import chess

@dataclass
class Verdict:
    status: str
    message: str
    san: str | None = None
    move: chess.Move | None = None
    candidates: list[str] = field(default_factory=list)

def parse_observation(text: str) -> chess.Board:
    """Принимает полный FEN или расстановку"""
    text = text.strip()
    if len(text.split()) == 1:
        text = f"{text} w - - 0 1"
    return chess.Board(text)

def _diff(a: chess.Board, b: chess.Board) -> list[str]:
    out = []
    for sq in chess.SQUARES:
        pa, pb = a.piece_at(sq), b.piece_at(sq)
        sa = pa.symbol() if pa else "."
        sb = pb.symbol() if pb else "."
        if sa != sb:
            out.append(f"{chess.square_name(sq)}: {sa}->{sb}")
    return out

def _castle_attempts(board: chess.Board) -> list[chess.Move]:
    if board.turn == chess.WHITE:
        home, short, long_ = chess.E1, (chess.H1, chess.G1), (chess.A1, chess.C1)
    else:
        home, short, long_ = chess.E8, (chess.H8, chess.G8), (chess.A8, chess.C8)
    if board.king(board.turn) != home:
        return []
    res = []
    for rook_sq, king_to in (short, long_):
        if board.piece_at(rook_sq) == chess.Piece(chess.ROOK, board.turn):
            res.append(chess.Move(home, king_to))
    return res

class Referee:
    """Хранит актуальную позицию и проверяет ходы, сделанные реальной доске."""

    def __init__(self, start_fen: str = chess.STARTING_FEN):
        self.start_fen = start_fen
        self.board = chess.Board(start_fen)
        self.history: list[chess.Board] = []

    def observe(self, observed_fen: str) -> Verdict:
        observed = parse_observation(observed_fen)
        target = observed.board_fen()
        current = self.board.board_fen()

        if target == current:
            return Verdict("no_change", "Хода нет")

        legal = self._matching(self.board, self.board.legal_moves, target)
        if legal:
            move = legal[0]
            san = self.board.san(move)
            self.history.append(self.board.copy())
            self.board.push(move)
            note = f" Вариантов распознано: {len(legal)})" if len(legal) > 1 else ""
            return Verdict("legal", f"Ход легален: {san}{note}", san=san, move=move)

        sanity = self._sanity(observed)
        if sanity:
            return Verdict("broken", sanity)

        pseudo = self._matching(self.board, self._pseudo(self.board), target)
        if pseudo:
            m = pseudo[0]
            try:
                san = self.board.san(m)
            except ValueError:
                san = m.uci()
            after = self.board.copy()
            after.push(m)
            if self.board.is_check():
                why = "Король под шахом, обратите на это внимание"
            elif after.was_into_check():
                why = "Король окажется под шахом"
            else:
                why = "Ход нарушает правила"
            return Verdict("illegal", f"Ход {san} нелегален — {why}.", san=san, move=m)

        opp = self.board.copy()
        opp.turn = not self.board.turn
        opp.clear_stack()
        if self._matching(opp, self._pseudo(opp), target):
            return Verdict(
                "wrong_side",
                f"Ход сделан не той стороной. Сейчас ходят "
                f"{'белые' if self.board.turn else 'чёрные'}.")

        changed = _diff(self.board, observed)
        shown = ", ".join(changed[:6]) + (" ..." if len(changed) > 6 else "")
        return Verdict(
            "not_a_single_move",
            f"Позиция невозможна после одного хода. Изменилось: {shown}")

    def undo(self) -> bool:
        if not self.history:
            return False
        self.board = self.history.pop()
        return True

    def reset(self):
        self.board = chess.Board(self.start_fen)
        self.history.clear()

    # Внутренние методы

    @staticmethod
    def _matching(base: chess.Board, moves, target: str) -> list[chess.Move]:
        res = []
        for m in moves:
            b = base.copy()
            try:
                b.push(m)
            except Exception:
                continue
            if b.board_fen() == target:
                res.append(m)
        return res

    @staticmethod
    def _pseudo(board: chess.Board) -> list[chess.Move]:
        moves = list(board.generate_pseudo_legal_moves()) + _castle_attempts(board)
        # Превращение пешки
        extra = []
        for m in moves:
            if board.piece_at(m.from_square) and \
                    board.piece_at(m.from_square).piece_type == chess.PAWN and \
                    chess.square_rank(m.to_square) in (0, 7):
                for p in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                    extra.append(chess.Move(m.from_square, m.to_square, promotion=p))
        return list({*moves, *extra})

    @staticmethod
    def _sanity(b: chess.Board) -> str | None:
        for color, name in ((chess.WHITE, "белого"), (chess.BLACK, "чёрного")):
            n = len(b.pieces(chess.KING, color))
            if n == 0:
                return f"На доске нет {name} короля — такую позицию нельзя получить"
            if n > 1:
                return f"На доске больше одного {name} короля"
        if len(b.pieces(chess.PAWN, chess.WHITE)) > 8 or \
                len(b.pieces(chess.PAWN, chess.BLACK)) > 8:
            return "Невозможная позиция, пешек больше 8"
        return None