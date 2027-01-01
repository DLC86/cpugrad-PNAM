// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: MIT

#pragma once

#include <barrier>
#include <cstddef>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace cpugrad
{
	// A thread for each worker, pinned to the worker's core (Worker::PinThread()), that runs one task per round. Run()
	// sets the task and runs a round on all the workers, returning when they have all finished. Start() and Wait() do the
	// same in two parts, so the calling thread can do other work while the round runs. The threads stop when the pool is
	// destroyed. The workers must outlive the pool.
	template <typename Worker>
	class WorkerPoolT
	{
		public:
			using Task = std::function<void(Worker& worker, size_t workerIndex)>;

			explicit WorkerPoolT(std::vector<std::unique_ptr<Worker>>& workers) :
				startBarrier((std::ptrdiff_t)workers.size() + 1),
				finishBarrier((std::ptrdiff_t)workers.size() + 1)
			{
				threads.reserve(workers.size());

				try
				{
					for (size_t w = 0; w < workers.size(); w++)
					{
						threads.emplace_back([this, &worker = *workers[w], w]()
						{
							worker.PinThread();

							while (true)
							{
								startBarrier.arrive_and_wait();

								if (stopping)
									break;

								task(worker, w);

								finishBarrier.arrive_and_wait();
							}
						});
					}
				}
				catch (...)
				{
					// If thread creation fails, drop the unstarted participants and release the others.
					for (size_t w = threads.size(); w < workers.size(); ++w)
						startBarrier.arrive_and_drop();
					StopThreads();
					throw;
				}
			}

			WorkerPoolT(const WorkerPoolT&) = delete;
			WorkerPoolT& operator=(const WorkerPoolT&) = delete;

			~WorkerPoolT()
			{
				// A round still running (Start() without Wait(), as when an exception leaves the caller) finishes first
				if (running)
					Wait();

				StopThreads();
			}

			size_t GetNumWorkers() const
			{
				return threads.size();
			}

			// Runs the task on every worker (each on its own thread), returning when they have all finished
			void Run(Task newTask)
			{
				Start(std::move(newTask));

				Wait();
			}

			// Starts the task on every worker and returns at once. Wait() must be called before the next Start() or Run().
			void Start(Task newTask)
			{
				task = std::move(newTask);

				startBarrier.arrive_and_wait();

				running = true;
			}

			// Returns when the round Start() began has finished on every worker
			void Wait()
			{
				finishBarrier.arrive_and_wait();

				running = false;
			}

		private:
			// The start barrier publishes the shutdown flag just as it publishes the next task.
			// Use std::thread rather than jthread/stop_token, which older Apple libc++ lacks.
			void StopThreads()
			{
				stopping = true;
				startBarrier.arrive_and_wait();
				for (auto& t : threads)
					t.join();
			}

			Task task;
			std::barrier<> startBarrier;
			std::barrier<> finishBarrier;
			bool running = false;	// between Start() and Wait()
			bool stopping = false;
			std::vector<std::thread> threads;
	};
}
