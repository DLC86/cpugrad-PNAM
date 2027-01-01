// SPDX-FileCopyrightText: 2026 DLC86 contributors
// SPDX-License-Identifier: MIT

#include "WorkerPool.h"
#include <iostream>

struct Worker
{
    void PinThread() { ++pins; }
    int pins = 0;
    int rounds = 0;
    size_t index = 0;
};

#define CHECK(x) do { if (!(x)) { std::cerr << "Failed at line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)

int main()
{
    for (size_t count : {0, 1, 4, 8})
    {
        std::vector<std::unique_ptr<Worker>> workers;
        for (size_t w = 0; w < count; ++w)
            workers.push_back(std::make_unique<Worker>());
        {
            cpugrad::WorkerPoolT<Worker> pool(workers);
            CHECK(pool.GetNumWorkers() == count);
            auto task = [](Worker& worker, size_t index) {
                ++worker.rounds;
                worker.index = index;
            };
            for (int round = 0; round < 100; ++round)
            {
                if (round % 2)
                    pool.Run(task);
                else
                {
                    pool.Start(task);
                    pool.Wait();
                }
                for (size_t w = 0; w < count; ++w)
                    CHECK(workers[w]->pins == 1 && workers[w]->rounds == round + 1 && workers[w]->index == w);
            }
            pool.Start(task); // destruction must finish the outstanding round and join
        }
        for (const auto& worker : workers)
            CHECK(worker->rounds == 101);
    }
    return 0;
}
