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
            return Verdict("no_change", self._status_text())

        if self.board.is_checkmate():
            return Verdict("broken", "Партия окончена: мат. Ходов больше нет.")

        legal = self._matching(self.board, self.board.legal_moves, target)
        if legal:
            move = legal[0]
            san = self.board.san(move)
            self.history.append(self.board.copy())
            self.board.push(move)
            note = f" (вариантов распознано: {len(legal)})" if len(legal) > 1 else ""
            return Verdict("legal", f"Ход легален: {san}{note}", san=san, move=move)

        sanity = self._sanity(observed)
        if sanity:
            return Verdict("broken", sanity)

        rec = self._reconstruct(observed)
        if rec is not None:
            _, frm, to = rec
            moved = self.board.piece_at(frm)
            if moved is not None and moved.color != self.board.turn:
                return Verdict(
                    "wrong_side",
                    f"Ход сделан не той стороной. Сейчас ходят "
                    f"{'белые' if self.board.turn else 'чёрные'}.")
            mv, why = self._diagnose(observed, frm, to)
            if mv is not None:
                san = self._safe_san(mv)
                return Verdict(
                    "illegal",
                    f"Ход {san} невозможен: {why}",
                    san=san, move=mv)
            if why:
                return Verdict("broken", why)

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

    def _status_text(self) -> str:
        b = self.board
        side = "белые" if b.turn else "чёрные"
        if b.is_checkmate():
            winner = "чёрные" if b.turn else "белые"
            return f"Мат. Партия окончена, победили {winner}."
        if b.is_stalemate():
            return "Пат — ничья. Ходов нет."
        if b.is_insufficient_material():
            return "Ничья: недостаточно материала для мата."
        if b.is_seventyfive_moves():
            return "Ничья по правилу 75 ходов."
        if b.is_fivefold_repetition():
            return "Ничья: пятикратное повторение позиции."
        chk = " Король под шахом." if b.is_check() else ""
        return f"Хода нет. Сейчас ходят {side}.{chk}"

    def _safe_san(self, move: chess.Move) -> str:
        try:
            return self.board.san(move)
        except Exception:
            return move.uci()

    @staticmethod
    def _sym(board: chess.Board, sq: int) -> str:
        p = board.piece_at(sq)
        return p.symbol() if p else "."

    def _reconstruct(self, observed: chess.Board):
        cur = self.board
        occupied = [sq for sq in chess.SQUARES if cur.piece_at(sq)]
        best = None
        for frm in occupied:
            piece = cur.piece_at(frm)
            for to in chess.SQUARES:
                if to == frm:
                    continue
                b = cur.copy()
                b.remove_piece_at(frm)
                b.remove_piece_at(to)
                b.set_piece_at(to, piece)
                diff = sum(
                    1 for sq in chess.SQUARES
                    if self._sym(b, sq) != self._sym(observed, sq)
                )
                if best is None or diff < best[0]:
                    best = (diff, frm, to)
        if best is None:
            return None
        # допустим небольшую неточность распознавания (1 клетка)
        if best[0] > 2:
            return None
        return best

    _PIECE_RU = {
        chess.PAWN: "пешка", chess.KNIGHT: "конь", chess.BISHOP: "слон",
        chess.ROOK: "ладья", chess.QUEEN: "ферзь", chess.KING: "король",
    }

    @staticmethod
    def _geom_ok(piece: chess.Piece, frm: int, to: int) -> bool:
        dr = chess.square_rank(to) - chess.square_rank(frm)
        dc = chess.square_file(to) - chess.square_file(frm)
        adr, adc = abs(dr), abs(dc)
        pt = piece.piece_type
        if pt == chess.KNIGHT:
            return (adr, adc) in ((1, 2), (2, 1))
        if pt == chess.BISHOP:
            return adr == adc and adr > 0
        if pt == chess.ROOK:
            return (dr == 0) != (dc == 0)
        if pt == chess.QUEEN:
            return (adr == adc and adr > 0) or ((dr == 0) != (dc == 0))
        if pt == chess.KING:
            return max(adr, adc) == 1
        if pt == chess.PAWN:
            fwd = 1 if piece.color == chess.WHITE else -1
            if adc == 1 and dr == fwd:
                return True
            if dc == 0 and dr in (fwd, 2 * fwd):
                return True
            return False
        return False

    def _blocked(self, piece: chess.Piece, frm: int, to: int) -> bool:
        pt = piece.piece_type
        if pt not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            if pt == chess.PAWN:
                if abs(chess.square_rank(to) - chess.square_rank(frm)) == 2:
                    mid = (frm + to) // 2
                    return self.board.piece_at(mid) is not None
            return False
        for sq in chess.SquareSet.between(frm, to):
            if self.board.piece_at(sq) is not None:
                return True
        return False

    def _diag_castle(self, frm: int, to: int):
        cur = self.board
        color = cur.turn
        move = chess.Move(frm, to)
        if cur.is_check():
            return move, "король под шахом — рокировка запрещена."
        if not cur.has_castling_rights(color):
            return move, "король или ладья уже ходили — рокировка невозможна."
        kingside = chess.square_file(to) == 6
        rank = chess.square_rank(frm)
        rook_sq = chess.square(7 if kingside else 0, rank)
        rook = cur.piece_at(rook_sq)
        if not (rook and rook.piece_type == chess.ROOK and rook.color == color):
            return move, "на месте ладьи нет своей ладьи — рокировка невозможна."
        path = [5, 6] if kingside else [1, 2, 3]
        for f in path:
            sq = chess.square(f, rank)
            if cur.piece_at(sq) is not None and sq != rook_sq:
                return move, "между королём и ладьёй есть фигуры — рокировка невозможна."
        for f in ([4, 5, 6] if kingside else [2, 3, 4]):
            sq = chess.square(f, rank)
            if cur.is_attacked_by(not color, sq):
                return move, "поле на пути короля под боем — рокировка запрещена."
        return move, "рокировка невозможна."

    def _diagnose(self, observed: chess.Board, frm: int, to: int):
        cur = self.board
        piece = cur.piece_at(frm)
        if piece is None:
            return None, "не удалось определить, какая фигура ходила."
        move = chess.Move(frm, to)

        if piece.color != cur.turn:
            return move, (f"ход сделан не той стороной. Сейчас ходят "
                          f"{'белые' if cur.turn else 'чёрные'}.")

        target = cur.piece_at(to)
        if target is not None and target.color == piece.color:
            return move, "попытка взять свою фигуру."

        if piece.piece_type == chess.KING and abs(
                chess.square_file(to) - chess.square_file(frm)) == 2:
            return self._diag_castle(frm, to)

        op = observed.piece_at(to)
        if piece.piece_type == chess.PAWN:
            rank = chess.square_rank(to)
            if rank in (0, 7) and op is not None and op.piece_type == chess.PAWN:
                return move, "пешка на последней горизонтали без превращения."
            dr = chess.square_rank(to) - chess.square_rank(frm)
            fwd = 1 if piece.color == chess.WHITE else -1
            if dr == 2 * fwd:
                start = 1 if piece.color == chess.WHITE else 6
                if chess.square_rank(frm) != start:
                    return move, "пешка не может идти на две клетки не со стартовой."
                if cur.piece_at((frm + to) // 2) is not None:
                    return move, "фигура перепрыгивает другие (поле перед пешкой занято)."

        if not self._geom_ok(piece, frm, to):
            return move, (f"фигура ходит не по правилам своего передвижения "
                          f"({self._PIECE_RU.get(piece.piece_type, 'фигура')}).")

        if self._blocked(piece, frm, to):
            return move, "фигура перепрыгивает другие (через занятые поля)."

        if cur.is_en_passant(move):
            b = cur.copy()
            b.push(move)
            if b.is_attacked_by(not piece.color, b.king(piece.color)):
                return move, "взятие на проходе оставляет короля под шахом."
            return move, "взятие на проходе невозможно в этой позиции."

        b = cur.copy()
        try:
            b.push(move)
        except Exception:
            return move, "ход нарушает правила."
        if b.king(piece.color) is not None and b.is_attacked_by(
                not piece.color, b.king(piece.color)):
            if piece.piece_type == chess.KING:
                return move, "король идёт на клетку под боем (подставление короля под шах)."
            if cur.is_check():
                return move, "король под шахом, и ход не устраняет шах."
            return move, "фигура открывает своего короля под шах."

        return move, "ход нарушает правила."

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