#pragma once
#include <map>
#include <unordered_map>
#include <vector>
#include <functional>
#include <cstdint>
#include <optional>
#include <chrono>

namespace lob {

enum class Side { BID, ASK };
enum class OrderType { LIMIT, MARKET, CANCEL };
enum class EventType { NEW_ORDER, CANCEL, FILL, PARTIAL_FILL, LIQUIDITY_SHOCK };

struct Order {
    uint64_t id;
    Side side;
    OrderType type;
    double price;
    int64_t size;
    int64_t remaining;
    int64_t timestamp_ns;
};

struct Trade {
    uint64_t aggressor_id;
    uint64_t passive_id;
    double price;
    int64_t size;
    int64_t timestamp_ns;
};

struct BookLevel {
    double price;
    int64_t total_size;
    int order_count;
};

struct Snapshot {
    std::vector<BookLevel> bids;  // sorted best-to-worst (descending)
    std::vector<BookLevel> asks;  // sorted best-to-worst (ascending)
    double mid_price;
    double spread;
    double spread_bps;
    int64_t timestamp_ns;
};

struct LOBStats {
    uint64_t total_orders;
    uint64_t total_trades;
    uint64_t total_cancels;
    uint64_t shock_events;
    double avg_spread_bps;
    double avg_bid_depth;
    double avg_ask_depth;
    double orders_per_sec;
};

// Callback types
using TradeCallback   = std::function<void(const Trade&)>;
using EventCallback   = std::function<void(EventType, const Order&)>;

// ------------------------------------------------------------------
// LimitOrderBook  –  O(log n) insert/cancel, O(1) best-bid/ask
// ------------------------------------------------------------------
class LimitOrderBook {
public:
    explicit LimitOrderBook(int depth_levels = 10);

    // Core operations
    std::vector<Trade> add_order(Order order);
    bool               cancel_order(uint64_t order_id);
    std::vector<Trade> apply_liquidity_shock(Side side, double price_impact, int64_t size);

    // Accessors
    Snapshot      get_snapshot(int levels = 10) const;
    LOBStats      get_stats()                   const;
    double        best_bid()                    const;
    double        best_ask()                    const;
    double        mid_price()                   const;
    double        spread()                      const;

    // Callbacks
    void set_trade_callback(TradeCallback cb)  { trade_cb_  = std::move(cb); }
    void set_event_callback(EventCallback cb)  { event_cb_  = std::move(cb); }

    void reset();

private:
    // price -> (total_size, queue of order_ids in FIFO order)
    using PriceLevel = std::pair<int64_t, std::vector<uint64_t>>;

    std::map<double, PriceLevel, std::greater<double>> bids_;  // descending
    std::map<double, PriceLevel>                       asks_;  // ascending
    std::unordered_map<uint64_t, Order>                orders_;

    int       depth_levels_;
    uint64_t  next_id_    = 1;
    LOBStats  stats_      {};
    double    spread_acc_ = 0.0;
    uint64_t  snap_count_ = 0;

    TradeCallback trade_cb_;
    EventCallback event_cb_;

    std::vector<Trade> match(Order& aggressor);
    Trade make_trade(Order& aggressor, Order& passive, int64_t qty);
};

} // namespace lob
