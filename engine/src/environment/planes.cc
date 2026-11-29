#include "environment/planes.h"
#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <array>
#include <vector>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace {

constexpr int MAX_NUM_NO_PROGRESS = 50;

}

// Check for AVX2 support at compile time
#if defined(__AVX2__)
#include <immintrin.h>
#define USE_AVX2 1
#else
#define USE_AVX2 0
#endif

// Stockfish bitboards are typically 64-bit integers where bit 0 is A1.
// This function maps the bitboard to the current plane iterator.
// Optimized: Uses bit-scanning intrinsics for O(popcount) instead of O(64)
template <typename T>
inline T plane_value(float value) {
    if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(value);
    } else {
        return value;
    }
}

template <typename T>
inline void set_bits_from_bitmap(Stockfish::Bitboard bb, T* curIt) {
    while (bb) {
        int idx = static_cast<int>(std::countr_zero(bb));
        curIt[idx] = plane_value<T>(1.0f);
        bb &= bb - 1;  // Clear lowest set bit
    }
}

// SIMD-optimized fill for 64 floats/halves (one chess board plane)
template <typename T>
inline void fill_plane(T* curIt, float value) {
#if USE_AVX2
    if constexpr (std::is_same_v<T, float>) {
        // AVX2: Fill 8 floats at a time (256 bits = 8 x 32-bit floats)
        __m256 val = _mm256_set1_ps(value);
        for (int i = 0; i < 64; i += 8) {
            _mm256_storeu_ps(curIt + i, val);
        }
        return;
    } else if constexpr (std::is_same_v<T, __half>) {
        __half hval = __float2half_rn(value);
        unsigned short bits;
        std::memcpy(&bits, &hval, sizeof(bits));
        __m256i val = _mm256_set1_epi16(static_cast<short>(bits));
        for (int i = 0; i < 64; i += 16) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(curIt + i), val);
        }
        return;
    }
#endif
    std::fill_n(curIt, 64, plane_value<T>(value));
}

template <typename T>
struct PlaneData {
    Board& board;
    T* inputPlanes;
    T* curIt;
    Stockfish::Color teamSide; 

    PlaneData(Board& board, T* inputPlanes, Stockfish::Color teamSide)
        : board(board), inputPlanes(inputPlanes), curIt(inputPlanes), teamSide(teamSide) {}

    inline void increment_channel() {
        curIt += 64;
    }

    inline void set_plane_to_value(float value) {
        fill_plane(curIt, value);
        increment_channel();
    }

    inline void set_plane_to_bitboard(Stockfish::Bitboard bb) {
        set_bits_from_bitmap(bb, curIt);
        increment_channel();
    }

    // Helper to determine if the specific board needs perspective flipping
    inline bool needs_flipping(int boardIdx) {
        if (boardIdx == 0) return teamSide == Stockfish::BLACK;
        return teamSide == Stockfish::WHITE;
    }
};

template <typename T>
inline void set_plane_pieces_board(PlaneData<T>& p, int boardIdx) {
    // Python logic: Board A uses (us, opponent), Board B uses (opponent, us)
    Stockfish::Color first = (boardIdx == 0) ? p.teamSide : ~p.teamSide;
    Stockfish::Color second = ~first;

    for (Stockfish::Color color : {first, second}) {
        for (Stockfish::PieceType piece : {Stockfish::PAWN, Stockfish::KNIGHT, Stockfish::BISHOP, Stockfish::ROOK, Stockfish::QUEEN, Stockfish::KING}) {
            Stockfish::Bitboard bb = p.board.pieces(boardIdx, color, piece);
            if (p.needs_flipping(boardIdx)) {
                bb = flip_vertical(bb);
            }
            p.set_plane_to_bitboard(bb);
        }
    }
}

template <typename T>
inline void set_plane_pockets_board(PlaneData<T>& p, int boardIdx) {
    Stockfish::Color first = (boardIdx == 0) ? p.teamSide : ~p.teamSide;
    Stockfish::Color second = ~first;

    for (Stockfish::Color color : {first, second}) {
        for (Stockfish::PieceType piece : {Stockfish::PAWN, Stockfish::KNIGHT, Stockfish::BISHOP, Stockfish::ROOK, Stockfish::QUEEN}) {
            float val = (float)p.board.count_in_hand(boardIdx, color, piece) / 16.0f;
            p.set_plane_to_value(val);
        }
    }
}

template <typename T>
inline void set_plane_promoted_pieces_board(PlaneData<T>& p, int boardIdx) {
    Stockfish::Color first = (boardIdx == 0) ? p.teamSide : ~p.teamSide;
    Stockfish::Color second = ~first;

    for (Stockfish::Color color : {first, second}) {
        Stockfish::Bitboard bb = p.board.promoted_pieces(boardIdx) & p.board.pieces(boardIdx, color); 
        if (p.needs_flipping(boardIdx)) {
            bb = flip_vertical(bb);
        }
        p.set_plane_to_bitboard(bb);
    }
}

template <typename T>
inline void set_plane_ep_square_board(PlaneData<T>& p, int boardIdx) {
    Stockfish::Bitboard bb = 0; 
    auto ep_sq = p.board.ep_square(boardIdx);
    if (ep_sq != Stockfish::SQ_NONE) {
        bb = 1ULL << ep_sq;
    }
    if (p.needs_flipping(boardIdx)) {
        bb = flip_vertical(bb);
    }
    p.set_plane_to_bitboard(bb);
}

template <typename T>
inline void set_plane_color_info_board(PlaneData<T>& p, int boardIdx) {
    // Python: Board A turn == team_side; Board B turn == not team_side
    Stockfish::Color expectedTurn = (boardIdx == 0) ? p.teamSide : ~p.teamSide;
    float val = (p.board.side_to_move(boardIdx) == expectedTurn) ? 1.0f : 0.0f; 
    p.set_plane_to_value(val);
}

template <typename T>
inline void set_plane_castling_rights_board(PlaneData<T>& p, int boardIdx) {
    // Note: Castling rights are usually evaluated on the original board state
    if (boardIdx == 0) {
        p.set_plane_to_value(p.board.can_castle(0, p.teamSide == Stockfish::WHITE ? Stockfish::WHITE_OO : Stockfish::BLACK_OO));
        p.set_plane_to_value(p.board.can_castle(0, p.teamSide == Stockfish::WHITE ? Stockfish::WHITE_OOO : Stockfish::BLACK_OOO));
        p.set_plane_to_value(p.board.can_castle(0, p.teamSide == Stockfish::WHITE ? Stockfish::BLACK_OO : Stockfish::WHITE_OO));
        p.set_plane_to_value(p.board.can_castle(0, p.teamSide == Stockfish::WHITE ? Stockfish::BLACK_OOO : Stockfish::WHITE_OOO));
    } else {
        // Board B logic: Kingside(not team_side), Queenside(not team_side), Kingside(team_side), Queenside(team_side)
        p.set_plane_to_value(p.board.can_castle(1, p.teamSide == Stockfish::WHITE ? Stockfish::BLACK_OO : Stockfish::WHITE_OO));
        p.set_plane_to_value(p.board.can_castle(1, p.teamSide == Stockfish::WHITE ? Stockfish::BLACK_OOO : Stockfish::WHITE_OOO));
        p.set_plane_to_value(p.board.can_castle(1, p.teamSide == Stockfish::WHITE ? Stockfish::WHITE_OO : Stockfish::BLACK_OO));
        p.set_plane_to_value(p.board.can_castle(1, p.teamSide == Stockfish::WHITE ? Stockfish::WHITE_OOO : Stockfish::BLACK_OOO));
    }
}

inline Stockfish::Square orient_square(Stockfish::Square square, bool flip) {
    return flip ? Stockfish::Square(static_cast<int>(square) ^ 56) : square;
}

template <typename T>
inline void set_plane_last_move_board(PlaneData<T>& p, int boardIdx) {
    const Stockfish::Move move = p.board.last_move(boardIdx);
    if (move == Stockfish::MOVE_NONE) {
        p.increment_channel();
        p.increment_channel();
        return;
    }

    const bool flip = p.needs_flipping(boardIdx);
    if (Stockfish::type_of(move) != Stockfish::DROP) {
        p.curIt[orient_square(Stockfish::from_sq(move), flip)] = plane_value<T>(1.0f);
    }
    p.increment_channel();
    p.curIt[orient_square(Stockfish::to_sq(move), flip)] = plane_value<T>(1.0f);
    p.increment_channel();
}

template <typename T>
inline void set_plane_history_board(PlaneData<T>& p, int boardIdx) {
    set_plane_last_move_board(p, boardIdx);
    const float halfmoveClock = std::min(
        p.board.rule50_count(boardIdx), MAX_NUM_NO_PROGRESS
    ) / static_cast<float>(MAX_NUM_NO_PROGRESS);
    p.set_plane_to_value(halfmoveClock);

    const int repetitions = p.board.repetition_count(boardIdx);
    p.set_plane_to_value(repetitions >= 2 ? 1.0f : 0.0f);
    p.set_plane_to_value(repetitions >= 3 ? 1.0f : 0.0f);
}

float clock_lead_plane_value(const TimeState& time, Stockfish::Color team) {
    if (!time.is_clocked()) {
        return time.lead_sit_right(team) ? 1.0f : -1.0f;
    }
    const int32_t lead = time.lead_ms(team);
    if (lead == 0) {
        return 0.0f;
    }
    const Stockfish::Color ahead = lead > 0 ? team : ~team;
    const double moves = std::abs(static_cast<double>(lead))
        / static_cast<double>(time.move_time_ms(ahead));
    const float size = static_cast<float>(std::min(1.0, std::log2(1.0 + moves) / 10.0));
    return lead > 0 ? size : -size;
}

float clock_speed_plane_value(const TimeState& time, Stockfish::Color team) {
    if (!time.is_clocked()) {
        return 0.0f;
    }
    const double ratio = static_cast<double>(time.move_time_ms(team))
        / static_cast<double>(time.move_time_ms(~team));
    return static_cast<float>(std::clamp(std::log2(ratio) / 5.0, -1.0, 1.0));
}

template <typename T>
void board_to_planes_impl(Board& board, T* inputPlanes, Stockfish::Color teamSide,
                          const TimeState& time) {
    // The sit plane is upstream's sit right (lead > 0), which is what the
    // network was trained on, also when SitGate is off and the tree lets
    // every team pass; 1 for every team under SitPlane always.
    const bool hasTimeAdvantage = time.sit_plane_right(teamSide);
    const float leadPlane = board.is_single_board()
        ? 0.0f : clock_lead_plane_value(time, teamSide);
    const float speedPlane = board.is_single_board()
        ? 0.0f : clock_speed_plane_value(time, teamSide);
    // Initialize all to 0 using SIMD when available
    constexpr size_t totalValues = NB_INPUT_VALUES();
#if USE_AVX2
    if constexpr (std::is_same_v<T, float>) {
        __m256 zero = _mm256_setzero_ps();
        for (size_t i = 0; i < totalValues; i += 8) {
            _mm256_storeu_ps(inputPlanes + i, zero);
        }
    } else if constexpr (std::is_same_v<T, __half>) {
        __m256i zero = _mm256_setzero_si256();
        for (size_t i = 0; i < totalValues; i += 16) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(inputPlanes + i), zero);
        }
    } else {
        std::fill_n(inputPlanes, totalValues, plane_value<T>(0.0f));
    }
#else
    std::fill_n(inputPlanes, totalValues, plane_value<T>(0.0f));
#endif
    PlaneData<T> planeData(board, inputPlanes, teamSide);
    
    // Process Board 0 (Channels 0-38)
    set_plane_pieces_board(planeData, 0);           
    set_plane_pockets_board(planeData, 0);          
    set_plane_promoted_pieces_board(planeData, 0);  
    set_plane_ep_square_board(planeData, 0);        
    set_plane_color_info_board(planeData, 0);       
    planeData.set_plane_to_value(1.0f);             // Constant plane
    set_plane_castling_rights_board(planeData, 0);  
    planeData.set_plane_to_value(!board.is_single_board() && hasTimeAdvantage ? 1.0f : 0.0f);
    set_plane_history_board(planeData, 0);
    planeData.set_plane_to_value(leadPlane);
    planeData.set_plane_to_value(speedPlane);

    // Single-board variants keep Board B at the starting position. Encode it
    // with the usual opposite-team perspective, including its metadata.
    // Process Board 1 (Channels 39-77)
    set_plane_pieces_board(planeData, 1);           
    set_plane_pockets_board(planeData, 1);          
    set_plane_promoted_pieces_board(planeData, 1);  
    set_plane_ep_square_board(planeData, 1);        
    set_plane_color_info_board(planeData, 1);       
    planeData.set_plane_to_value(1.0f);             // Constant plane
    set_plane_castling_rights_board(planeData, 1);  
    planeData.set_plane_to_value(!board.is_single_board() && hasTimeAdvantage ? 1.0f : 0.0f);
    set_plane_history_board(planeData, 1);
    // The clock is the team's, so both boards carry the same two values.
    planeData.set_plane_to_value(leadPlane);
    planeData.set_plane_to_value(speedPlane);
}

void wide_extra_planes(Board& board, Stockfish::Color team, const TimeState& time,
                       float* extras) {
    std::fill_n(extras, NB_WIDE_EXTRA_VALUES, 0.0f);
    constexpr Stockfish::PieceType pocketTypes[5] = {
        Stockfish::PAWN, Stockfish::KNIGHT, Stockfish::BISHOP, Stockfish::ROOK, Stockfish::QUEEN};
    const bool timing = time.wide_timing() && !board.is_single_board();
    for (int boardIdx = 0; boardIdx < 2; ++boardIdx) {
        float* out = extras + boardIdx * NB_WIDE_EXTRA_CHANNELS_PER_BOARD;
        // Our colour on this board: the team's on A, the other on B.
        const Stockfish::Color ours = boardIdx == 0 ? team : ~team;
        const int ourSeat = TimeState::seat_of(boardIdx, ours);
        const int theirSeat = TimeState::seat_of(boardIdx, ~ours);
        if (timing) {
            const int seats[2] = {ourSeat, theirSeat};
            for (int which = 0; which < 2; ++which) {
                const double t = std::max(0, time.seat_clock_ms(seats[which])) / 1000.0;
                out[2 * which] = static_cast<float>(std::min(t / 300.0, 1.0));
                out[2 * which + 1] = static_cast<float>(std::exp(-t / 10.0));
            }
            const double e = std::max(0, time.board_elapsed_ms(boardIdx)) / 1000.0;
            out[4] = static_cast<float>(std::min(e / 10.0, 1.0));
            out[5] = static_cast<float>(1.0 - std::exp(-e / 2.0));
        }
        for (int type = 0; type < 5; ++type) {
            out[6 + type] = board.count_in_hand(boardIdx, ours, pocketTypes[type]) > 0 ? 1.0f : 0.0f;
            out[11 + type] = board.count_in_hand(boardIdx, ~ours, pocketTypes[type]) > 0 ? 1.0f : 0.0f;
            if (timing) {
                out[16 + type] = std::min(time.recent_landings(ourSeat, pocketTypes[type]) / 2.0f, 1.0f);
                out[21 + type] = std::min(time.recent_landings(theirSeat, pocketTypes[type]) / 2.0f, 1.0f);
            }
        }
    }
}

bool parse_seat_arrivals(const std::string& text,
                         std::array<SeatLanding, MAX_RECENT_LANDINGS>& landings,
                         std::string* error) {
    std::string compact = text;
    compact.erase(std::remove_if(compact.begin(), compact.end(),
                                 [](unsigned char c) { return std::isspace(c); }),
                  compact.end());
    static const std::string seats[4] = {"aw", "ab", "bw", "bb"};
    static const std::string pieces = "pnbrq";
    std::vector<SeatLanding> parsed;
    std::stringstream items(compact);
    for (std::string item; std::getline(items, item, ',');) {
        if (item.empty()) {
            continue;
        }
        const size_t first = item.find(':');
        const size_t second = first == std::string::npos ? first : item.find(':', first + 1);
        int seat = -1;
        int type = 0;
        long long ago = -1;
        if (second != std::string::npos) {
            std::string pocket = item.substr(0, first);
            std::transform(pocket.begin(), pocket.end(), pocket.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            for (int index = 0; index < 4; ++index) {
                seat = pocket == seats[index] ? index : seat;
            }
            const std::string piece = item.substr(first + 1, second - first - 1);
            const size_t found = piece.size() == 1
                ? pieces.find(static_cast<char>(std::tolower(static_cast<unsigned char>(piece[0]))))
                : std::string::npos;
            type = found == std::string::npos ? 0 : static_cast<int>(found) + 1;
            try {
                size_t used = 0;
                const std::string number = item.substr(second + 1);
                ago = std::stoll(number, &used);
                if (used != number.size()) ago = -1;
            } catch (const std::exception&) {
                ago = -1;
            }
        }
        if (seat < 0 || type == 0 || ago < 0) {
            if (error) {
                *error = item;
            }
            return false;
        }
        if (ago < RECENT_LANDING_WINDOW_MS) {
            parsed.push_back(SeatLanding{static_cast<int8_t>(seat), static_cast<int8_t>(type),
                                         static_cast<int32_t>(ago)});
        }
    }
    std::stable_sort(parsed.begin(), parsed.end(),
                     [](const SeatLanding& a, const SeatLanding& b) { return a.agoMs < b.agoMs; });
    landings = {};
    for (size_t index = 0; index < parsed.size() && index < MAX_RECENT_LANDINGS; ++index) {
        landings[index] = parsed[index];
    }
    return true;
}

void board_to_wide_planes(Board& board, float* inputPlanes, Stockfish::Color teamSide,
                          const TimeState& time) {
    std::vector<float> narrow(NB_INPUT_VALUES());
    std::array<float, NB_WIDE_EXTRA_VALUES> extras{};
    board_to_planes(board, narrow.data(), teamSide, time);
    wide_extra_planes(board, teamSide, time, extras.data());
    widen_planes(narrow.data(), extras.data(), inputPlanes, 1, [](float v) { return v; });
}

void board_to_planes(Board& board, float* inputPlanes, Stockfish::Color teamSide,
                     const TimeState& time) {
    board_to_planes_impl(board, inputPlanes, teamSide, time);
}

void board_to_planes(Board& board, float* inputPlanes, Stockfish::Color teamSide, bool hasTimeAdvantage) {
    board_to_planes_impl(board, inputPlanes, teamSide,
                         TimeState::legacy(teamSide, hasTimeAdvantage));
}

#if defined(HIVEMIND_BACKEND_TENSORRT) || defined(HIVEMIND_ORT_FP16)
void board_to_planes(Board& board, __half* inputPlanes, Stockfish::Color teamSide,
                     const TimeState& time) {
    board_to_planes_impl(board, inputPlanes, teamSide, time);
}

void board_to_planes(Board& board, __half* inputPlanes, Stockfish::Color teamSide, bool hasTimeAdvantage) {
    board_to_planes_impl(board, inputPlanes, teamSide,
                         TimeState::legacy(teamSide, hasTimeAdvantage));
}
#endif
