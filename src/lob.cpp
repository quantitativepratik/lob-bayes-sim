#include "lob.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <chrono>

namespace lob {

static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

LimitOrderBook::LimitOrderBook(int depth_levels) : depth_levels_(depth_levels) {}

// ---------------------------------------------------------------
void LimitOrderBook::reset() {
    bids_.clear(); asks_.clear(); orders_.clear();
    stats_      = {};
    spread_acc_ = 0.0;
    snap_count_ = 0;
    next_id_    = 1;
}

double LimitOrderBook::best_bid() const {
    return bids_.empty() ? 0.0 : bids_.begin()->first;
}
double LimitOrderBook::best_ask() const {
    return asks_.empty() ? 0.0 : asks_.begin()->first;
}
double LimitOrderBook::mid_price() const {
    if (bids_.empty() || asks_.empty()) return 0.0;
    return 0.5 * (best_bid() + best_ask());
}
double LimitOrderBook::spread() const {
    if (bids_.empty() || asks_.empty()) return 0.0;
    return best_ask() - best_bid();
}

// ---------------------------------------------------------------
std::vector<Trade> LimitOrderBook::add_order(Order order) {
    if (order.id == 0) order.id = next_id_++;
    order.remaining   = order.size;
    order.timestamp_ns = now_ns();

    ++stats_.total_orders;
    if (event_cb_) event_cb_(EventType::NEW_ORDER, order);

    if (order.type == OrderType::MARKET) {
        // Market orders match immediately against the book
        auto trades = match(order);
        return trades;
    }

    // Limit order: attempt passive fill first, then rest on book
    auto trades = match(order);

    if (order.remaining > 0) {
        if (order.side == Side::BID) {
            auto& lvl = bids_[order.price];
            lvl.first += order.remaining;
            lvl.second.push_back(order.id);
        } else {
            auto& lvl = asks_[order.price];
            lvl.first += order.remaining;
            lvl.second.push_back(order.id);
        }
        orders_[order.id] = order;
    }

    // Track spread stats
    if (!bids_.empty() && !asks_.empty()) {
        double sp = spread();
        double mid = mid_price();
        if (mid > 0) {
            spread_acc_ += sp / mid * 10000.0;
            ++snap_count_;
        }
    }

    return trades;
}

// ---------------------------------------------------------------
bool LimitOrderBook::cancel_order(uint64_t id) {
    auto it = orders_.find(id);
    if (it == orders_.end()) return false;

    const Order& o = it->second;
    ++stats_.total_cancels;
    if (event_cb_) event_cb_(EventType::CANCEL, o);

    if (o.side == Side::BID) {
        auto bit = bids_.find(o.price);
        if (bit != bids_.end()) {
            bit->second.first -= o.remaining;
            auto& q = bit->second.second;
            q.erase(std::remove(q.begin(), q.end(), id), q.end());
            if (bit->second.first <= 0) bids_.erase(bit);
        }
    } else {
        auto ait = asks_.find(o.price);
        if (ait != asks_.end()) {
            ait->second.first -= o.remaining;
            auto& q = ait->second.second;
            q.erase(std::remove(q.begin(), q.end(), id), q.end());
            if (ait->second.first <= 0) asks_.erase(ait);
        }
    }
    orders_.erase(it);
    return true;
}

// ---------------------------------------------------------------
std::vector<Trade> LimitOrderBook::apply_liquidity_shock(
        Side side, double price_impact, int64_t size) {
    ++stats_.shock_events;

    // Remove liquidity from affected side
    if (side == Side::BID && !bids_.empty()) {
        auto it = bids_.begin();
        int64_t remaining = size;
        while (it != bids_.end() && remaining > 0) {
            int64_t consume = std::min(remaining, it->second.first);
            remaining -= consume;
            it->second.first -= consume;
            if (it->second.first <= 0) {
                for (auto oid : it->second.second) orders_.erase(oid);
                it = bids_.erase(it);
            } else ++it;
        }
    } else if (side == Side::ASK && !asks_.empty()) {
        auto it = asks_.begin();
        int64_t remaining = size;
        while (it != asks_.end() && remaining > 0) {
            int64_t consume = std::min(remaining, it->second.first);
            remaining -= consume;
            it->second.first -= consume;
            if (it->second.first <= 0) {
                for (auto oid : it->second.second) orders_.erase(oid);
                it = asks_.erase(it);
            } else ++it;
        }
    }
    return {};
}

// ---------------------------------------------------------------
std::vector<Trade> LimitOrderBook::match(Order& aggressor) {
    std::vector<Trade> trades;

    auto try_match = [&](auto& passive_side) {
        while (aggressor.remaining > 0 && !passive_side.empty()) {
            auto pit = passive_side.begin();
            double passive_price = pit->first;

            // Crossing condition
            bool crosses = (aggressor.side == Side::BID)
                ? (aggressor.type == OrderType::MARKET || aggressor.price >= passive_price)
                : (aggressor.type == OrderType::MARKET || aggressor.price <= passive_price);

            if (!crosses) break;

            auto& [total_sz, queue] = pit->second;
            while (aggressor.remaining > 0 && !queue.empty()) {
                uint64_t pid   = queue.front();
                auto oit       = orders_.find(pid);
                if (oit == orders_.end()) { queue.erase(queue.begin()); continue; }

                Order& passive = oit->second;
                int64_t qty    = std::min(aggressor.remaining, passive.remaining);

                Trade t = make_trade(aggressor, passive, qty);
                trades.push_back(t);
                if (trade_cb_) trade_cb_(t);

                aggressor.remaining -= qty;
                passive.remaining   -= qty;
                total_sz            -= qty;

                if (passive.remaining == 0) {
                    queue.erase(queue.begin());
                    orders_.erase(oit);
                }
            }
            if (total_sz <= 0) passive_side.erase(pit);
        }
    };

    if (aggressor.side == Side::BID) try_match(asks_);
    else                              try_match(bids_);

    return trades;
}

Trade LimitOrderBook::make_trade(Order& aggressor, Order& passive, int64_t qty) {
    ++stats_.total_trades;
    EventType et = (aggressor.remaining == qty)
                 ? EventType::FILL : EventType::PARTIAL_FILL;
    if (event_cb_) event_cb_(et, aggressor);
    return Trade{aggressor.id, passive.id, passive.price, qty, now_ns()};
}

// ---------------------------------------------------------------
Snapshot LimitOrderBook::get_snapshot(int levels) const {
    Snapshot snap;
    snap.timestamp_ns = now_ns();

    int n = 0;
    for (auto& [price, lvl] : bids_) {
        if (n++ >= levels) break;
        snap.bids.push_back({price, lvl.first, (int)lvl.second.size()});
    }
    n = 0;
    for (auto& [price, lvl] : asks_) {
        if (n++ >= levels) break;
        snap.asks.push_back({price, lvl.first, (int)lvl.second.size()});
    }

    snap.mid_price  = mid_price();
    snap.spread     = spread();
    snap.spread_bps = (snap.mid_price > 0)
                    ? snap.spread / snap.mid_price * 10000.0 : 0.0;
    return snap;
}

LOBStats LimitOrderBook::get_stats() const {
    LOBStats s = stats_;
    s.avg_spread_bps = (snap_count_ > 0) ? spread_acc_ / snap_count_ : 0.0;
    return s;
}

} // namespace lob
