import os
import traceback
from multiprocessing import Queue, Process


def chunked_worker(worker_id, map_func, args, results_queue=None, init_ctx_func=None, global_hparams=None, gezi_bin_dict=None):
    if global_hparams is not None:
        from utils.hparams import hparams
        hparams.clear()
        hparams.update(global_hparams)
    if gezi_bin_dict:
        try:
            from data_gen.singing.binarize import GeZiBinarizer
            GeZiBinarizer.item2midi.update(gezi_bin_dict['item2midi'])
            GeZiBinarizer.item2midi_dur.update(gezi_bin_dict['item2midi_dur'])
            GeZiBinarizer.item2is_slur.update(gezi_bin_dict['item2is_slur'])
            GeZiBinarizer.item2wdb.update(gezi_bin_dict['item2wdb'])
            GeZiBinarizer.item2uv.update(gezi_bin_dict['item2uv'])
        except Exception as e:
            traceback.print_exc()
    ctx = init_ctx_func(worker_id) if init_ctx_func is not None else None
    for job_idx, arg in args:
        try:
            if ctx is not None:
                res = map_func(*arg, ctx=ctx)
            else:
                res = map_func(*arg)
            results_queue.put((job_idx, res))
        except:
            traceback.print_exc()
            results_queue.put((job_idx, None))

def chunked_multiprocess_run(map_func, args, num_workers=None, ordered=True, init_ctx_func=None, q_max_size=1000):
    args = zip(range(len(args)), args) # 加上序号
    args = list(args)
    n_jobs = len(args)
    if num_workers is None:
        num_workers = int(os.getenv('N_PROC', os.cpu_count()))
    results_queues = []
    if ordered:
        for i in range(num_workers):
            results_queues.append(Queue(maxsize=q_max_size // num_workers)) # 创建通信队列
    else:
        results_queue = Queue(maxsize=q_max_size)
        for i in range(num_workers):
            results_queues.append(results_queue)
    workers = []
    from utils.hparams import hparams as hp
    hparams_dict = dict(hp)
    
    gezi_bin_dict = {}
    try:
        from data_gen.singing.binarize import GeZiBinarizer
        gezi_bin_dict = {
            'item2midi': dict(GeZiBinarizer.item2midi),
            'item2midi_dur': dict(GeZiBinarizer.item2midi_dur),
            'item2is_slur': dict(GeZiBinarizer.item2is_slur),
            'item2wdb': dict(GeZiBinarizer.item2wdb),
            'item2uv': dict(GeZiBinarizer.item2uv)
        }
    except Exception as e:
        pass

    for i in range(num_workers):
        args_worker = args[i::num_workers] # 数据分割给num_workers个进程来处理
        p = Process(target=chunked_worker, args=(
            i, map_func, args_worker, results_queues[i], init_ctx_func, hparams_dict, gezi_bin_dict), daemon=True)
        workers.append(p)
        p.start()
    for n_finished in range(n_jobs):
        results_queue = results_queues[n_finished % num_workers]
        job_idx, res = results_queue.get()
        assert job_idx == n_finished or not ordered, (job_idx, n_finished) # 保证顺序
        yield res
    for w in workers:
        w.join()
        w.close()
