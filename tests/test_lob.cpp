#include "lob.hpp"
#include <cassert>
#include <iostream>
#include <cmath>

void test_empty_book() {
    lob::LimitOrderBook book;
    assert(book.best_bid() == 0.0);
    assert(book.best_ask() == 0.0);
    assert(book.mid_price() == 0.0);
    std::cout << "[PASS] test_empty_book\n";
}

void test_single_level() {
    lob::LimitOrderBook book;
    book.add_order({1, lob::Side::BID, lob::OrderType::LIMIT, 99.5, 100});
    book.add_order({2, lob::Side::ASK, lob::OrderType::LIMIT, 100.5, 100});
    assert(std::abs(book.best_bid() - 99.5) < 1e-9);
    assert(std::abs(book.best_ask() - 100.5) < 1e-9);
    assert(std::abs(book.spread() - 1.0) < 1e-9);
    std::cout << "[PASS] test_single_level\n";
}

void test_matching() {
    lob::LimitOrderBook book;
    book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.0, 200});
    auto trades = book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT, 100.0, 150});
    assert(trades.size() == 1);
    assert(trades[0].size == 150);
    assert(std::abs(trades[0].price - 100.0) < 1e-9);
    std::cout << "[PASS] test_matching\n";
}

void test_partial_fill() {
    lob::LimitOrderBook book;
    book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.0, 50});
    auto trades = book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT, 100.0, 200});
    assert(trades.size() == 1);
    assert(trades[0].size == 50);
    // Remaining 150 should rest on bid side
    assert(std::abs(book.best_bid() - 100.0) < 1e-9);
    std::cout << "[PASS] test_partial_fill\n";
}

void test_cancel() {
    lob::LimitOrderBook book;
    auto trades = book.add_order({42, lob::Side::BID, lob::OrderType::LIMIT, 99.0, 100});
    assert(trades.empty());
    assert(book.cancel_order(42));
    assert(book.best_bid() == 0.0);
    std::cout << "[PASS] test_cancel\n";
}

void test_price_priority() {
    lob::LimitOrderBook book;
    book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 101.0, 100});
    book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.0, 100});
    book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 102.0, 100});
    assert(std::abs(book.best_ask() - 100.0) < 1e-9);
    std::cout << "[PASS] test_price_priority\n";
}

void test_snapshot() {
    lob::LimitOrderBook book;
    for (int i = 1; i <= 5; ++i) {
        book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT, 100.0 - i * 0.1, 100});
        book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.0 + i * 0.1, 100});
    }
    auto snap = book.get_snapshot(5);
    assert(snap.bids.size() == 5);
    assert(snap.asks.size() == 5);
    assert(snap.spread_bps > 0);
    std::cout << "[PASS] test_snapshot\n";
}

void test_liquidity_shock() {
    lob::LimitOrderBook book;
    book.add_order({0, lob::Side::BID, lob::OrderType::LIMIT, 99.5, 1000});
    book.apply_liquidity_shock(lob::Side::BID, 0.0, 1000);
    // All bid liquidity consumed
    assert(book.best_bid() == 0.0);
    std::cout << "[PASS] test_liquidity_shock\n";
}

void test_market_order() {
    lob::LimitOrderBook book;
    book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.0, 500});
    book.add_order({0, lob::Side::ASK, lob::OrderType::LIMIT, 100.5, 500});
    auto trades = book.add_order({0, lob::Side::BID, lob::OrderType::MARKET, 0, 600});
    // Should sweep two levels
    assert(trades.size() == 2);
    assert(trades[0].price == 100.0);
    assert(trades[1].price == 100.5);
    std::cout << "[PASS] test_market_order\n";
}

int main() {
    std::cout << "=== LOB Unit Tests ===\n";
    test_empty_book();
    test_single_level();
    test_matching();
    test_partial_fill();
    test_cancel();
    test_price_priority();
    test_snapshot();
    test_liquidity_shock();
    test_market_order();
    std::cout << "\nAll LOB tests passed.\n";
    return 0;
}
