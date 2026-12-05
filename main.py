import pyopencl as opencl
import pyopencl.cltypes as clypes
import numpy
import random
from math import *

coext = opencl.create_some_context(answers=[open("anser.txt").read()])

string = "İsmethan "
#"The_quick.brown,lazy "
volary = "".join(list(set(string)))
mbedin = {char: volary.index(char) for char in string}

#zero-copy array
def array(shape, adiid=False, dtype=clypes.half):
    np_dtype = numpy.float16 if dtype == clypes.half else numpy.int32
    host_array = opencl.csvm_empty(coext, shape, np_dtype)  # no queue = uses internal in-order queue
    if adiid:
        host_array[:] = numpy.random.rand(*shape).astype(np_dtype)
    cl_buf = opencl.SVM(host_array)
    cl_buf.shape = shape
    cl_buf.dtype = dtype
    cl_buf.cpu_array = host_array
    return cl_buf

opt_length = len(string)*3
rank=5 # embedding rank, min 3
vo_size=len(volary)

weights = array((rank,vo_size,2), 1)
output = array((opt_length+1,), 0, clypes.int)
error = array((1,))
debug = array((vo_size,2))

output.cpu_array[0] = mbedin[string[0]]

# Create out-of-order queue after SVM allocations
queue = opencl.CommandQueue(coext) #properties=opencl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE

# lower bound: 1.004 - upper bound: 200
alpha = 1.5
# Reduction macro. Reduces to reduction_data[loclx][0] in log(opspe steps.)
reduce = lambda souce, value, fn, case="true", dimens=("locl0","locl1"): f"""
    //{( dimen0 := dimens[0] )}
    //{( dimen1 := dimens[1] )}
    if ({case} && {dimen1} < {next_power_of_2 - vo_size})
        {souce}[{vo_size}+{dimen1}] = {value};
    barrier(CLK_LOCAL_MEM_FENCE);
    if ({case} && {dimen1}%2 == 0)
        reduction_data[{dimen0}][{dimen1}] = {fn}({souce}[{dimen1}], {souce}[{dimen1}+1]);
    //{( depth := ceil(log2(vo_size)) )}
    {"".join(f"""
    barrier(CLK_LOCAL_MEM_FENCE);
    if ({case} && {dimen1}%{2**(n+1)} == 0)
        reduction_data[{dimen0}][{dimen1}] = {fn}(reduction_data[{dimen0}][{dimen1}], reduction_data[{dimen0}][{dimen1}+{2**n}]);
    """ for n in range(1, depth)) }
    """

thdns = rank, vo_size #thread dimensions

init = f"""
    global half (*weights){"".join(f"[{dimen}]" for dimen in weights.shape[1:])} = _weights;

    int locl0 = get_local_id(0);
    #define rnk_n locl0
    int locl1 = get_local_id(1);
    #define vly_n locl1
    int thd_n = locl1*{thdns[0]} + locl0;

    //{( next_power_of_2 := 2**ceil(log2(max(*thdns))) )} //next power of 2 of maximum of thread dimensions
    local half temporary[{vo_size}][{next_power_of_2}];
    local half scors[{next_power_of_2}];
    local half reduction_data[{max(*thdns)}][{next_power_of_2}];
    local half tau,taumn,taumx, entmx[3][{next_power_of_2}]; //data for finding tau in alpha-entmax
    local bool converged;
    """
irloop = f"""
    barrier(CLK_LOCAL_MEM_FENCE);
    {reduce("temporary[locl1]", "0.0h", "add", dimens=("locl1","locl0"))}
    if (!locl0)
        scors[locl1] = reduction_data[locl1][0] * {alpha-1}h;  // pre-scaled sum of inputs for entmax

    // find tau for alpha entmax:

    //initialize
    barrier(CLK_LOCAL_MEM_FENCE);
    {reduce("scors", "-HUGE_VAL", "max", "!locl0")}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!thd_n)
    {{
        taumn = reduction_data[0][0] - 1;
        taumx = reduction_data[0][0] - pow({vo_size}.h, {1-alpha}h);
        tau = (taumn + taumx) / 2;
        //converged = 0;
    }}

    if (!thd_n) converged = false;
    barrier(CLK_LOCAL_MEM_FENCE);
    while (true)
    {{
        if (!locl0)
            entmx[locl0][locl1] = pow(max(0.h, scors[locl1] - tau), {1/(alpha - 1)}h - locl0);
        barrier(CLK_LOCAL_MEM_FENCE);
        {reduce("entmx[locl0]", "0.0h", "add", "true")}

        if (!thd_n)
        {{
            half p = reduction_data[0][0] - 1;
            if (p < 0)
                taumx = tau;  // sum < 1 means tau too high
            else
                taumn = tau;  // sum > 1 means tau too low
            tau = (taumn+taumx)/2;
            if (fabs(p) < 0.3h || tau == taumn || tau == taumx)  // stop if half precision limit is reached
                converged = true;
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
        if (converged) break;
    }}
    """

kerns = f"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define add(a,b) ((a)+(b))

kernel void infer (global half* _weights, global int* output)
{{
    constant half random[] = {{{", ".join(f"{numpy.random.rand():f}h" for _ in range(opt_length))}}};
    {init}
    local int samples[{next_power_of_2}];
    if (!locl0 && locl1 < {next_power_of_2 - vo_size})
        samples[{vo_size}+locl1] = 0;
    for (char n=0; n<{opt_length}; n++)
    {{
        temporary[locl1][locl0] = weights[locl0][output[n]][0] * weights[locl0][locl1][1];
        {irloop}
        if (!locl0 && locl1 < {next_power_of_2 - vo_size})
            entmx[0][{vo_size}+locl1] = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!locl0 && locl1%2 == 0)
            reduction_data[0][locl1] = entmx[0][locl1] + entmx[0][locl1+1],
            samples[locl1] = random[n] * reduction_data[0][locl1] < entmx[0][locl1] ? locl1 : locl1+1;
        //{( depth := ceil(log2(vo_size))-1 )}
        {"".join(f"""
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!locl0 && locl1%{2**(n+1)} == 0)
            reduction_data[0][locl1] = reduction_data[0][locl1] + reduction_data[0][locl1+{2**n}],
            samples[locl1] = random[n] * reduction_data[0][locl1] > reduction_data[0][locl1+{2**n}] ? samples[locl1] : samples[locl1+{2**n}];
        """ for n in range(1, depth+1)) }

        if (!thd_n)
            output[n+1] = samples[0];
    }}
}}
kernel void loss (global half* _weights, char input, char correct, global half* error)
{{
    {init}
    temporary[locl1][locl0] = weights[locl0][input][0] * weights[locl0][locl1][1];
    {irloop}
    barrier(CLK_LOCAL_MEM_FENCE);

    // alpha-entmax loss
    local half array[{vo_size}];
    if (!locl0)
        array[locl1] = entmx[0][locl1] * scors[locl1] / {alpha-1}h + (entmx[0][locl1] - pow(entmx[0][locl1], {alpha}h)) / {alpha*(alpha-1)};
    barrier(CLK_LOCAL_MEM_FENCE);
    {reduce("array", "0.0h", "add", "locl0==0")}
    if (!thd_n)
        error[0] = reduction_data[0][0] - scors[correct] / {alpha - 1}h;
        
}}
kernel void train (global half* _weights, char input, char correct, global half* _debug)
{{
    {init}
    temporary[locl1][locl0] = weights[locl0][input][0] * weights[locl0][locl1][1];
    {irloop}

    global half (*debug){"".join(f"[{dimen}]" for dimen in debug.shape[1:])} = (global half (*){"".join(f"[{dimen}]" for dimen in debug.shape[1:])})_debug;
    barrier(CLK_LOCAL_MEM_FENCE);

    local half z_gradient[{vo_size}]; local half w1i_gradient[{rank}][{next_power_of_2}];
    if (!locl0)
        z_gradient[locl1] = entmx[0][locl1] - (locl1==correct),
        debug[locl1][0] = entmx[0][locl1];
    barrier(CLK_LOCAL_MEM_FENCE);

    #define learning_rate 0.06h
    w1i_gradient[locl0][locl1] = z_gradient[locl1] * weights[locl0][locl1][1];
    weights[locl0][locl1][1] -= z_gradient[locl1] * weights[locl0][input][0] * learning_rate;
    barrier(CLK_LOCAL_MEM_FENCE);
    {reduce("w1i_gradient[locl0]", "0.0h", "add")}
    barrier(CLK_LOCAL_MEM_FENCE);
    weights[locl0][input][0] -= reduction_data[locl0][0] * learning_rate;
}}
"""

#print(kerns)
print("building kernels...")
prg = opencl.Program(coext, kerns).build()
infer = prg.infer
loss = prg.loss
train = prg.train

print(f"vocabulary: *{volary}*")

earst=0 #early stop
enqueue_batch=4
epoch=4444
for _ in range(epoch//enqueue_batch):
    #train batch
    for _ in range(enqueue_batch):
        for ipt,correct in random.sample([string[nex] + string[(nex+1)%len(string)] for nex in range(len(string))], len(string)):
            train(queue, thdns, None, weights, clypes.char(mbedin[ipt]), clypes.char(mbedin[correct]), debug)
    
    #observe loss
    losses = []
    for ipt,correct in [string[nex] + string[(nex+1)%len(string)] for nex in range(len(string))]:
        loss(queue, thdns, None, weights, clypes.char(mbedin[ipt]), clypes.char(mbedin[correct]), error)
        queue.finish()
        losses.append(error.cpu_array[0])

    #sample output
    infer(queue, thdns, None, weights, output).wait()
    decoded = ''.join(volary[output.cpu_array[i]] for i in range(opt_length+1))
    print(f"decoded output sequence: {decoded} error:{sum(losses)}")

    #early stop
    if all(lossv < -5 for lossv in losses):
        earst=1
        for nex in range(len(string)):
            train(queue, thdns, None, weights, clypes.char(mbedin[string[nex]]), clypes.char(mbedin[string[(nex+1)%len(string)]]), debug).wait()
            print(f"train Debug: \n{debug.cpu_array}")
        print(f"vocabulary: *{volary}*")
        print("Early stop triggered.")
        break
#show debug if all epochs are done but early stop is not triggered (loss is still high)
if not earst:
    for nex in range(len(string)):
        train(queue, thdns, None, weights, clypes.char(mbedin[string[nex]]), clypes.char(mbedin[string[(nex+1)%len(string)]]), debug).wait()
        print(f"train Debug: \n{debug.cpu_array}")
    print(f"vocabulary: *{volary}*")
    print("Early stop not triggered, but epochs are done.")

