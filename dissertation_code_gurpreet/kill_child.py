import psutil

def kill_proc_tree(pid, include_parent=True):
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        
        for child in children:
            child.terminate()
            
        gone, alive = psutil.wait_procs(children, timeout=3)
        if include_parent:
            parent.terminate()
            parent.wait(5)
    except psutil.NoSuchProcess:
        print("Process already gone.")

kill_proc_tree(2969407)