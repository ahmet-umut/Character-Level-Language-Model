import pyopencl as opencl
import pyopencl.cltypes as clypes
import numpy
import random
from math import *

coext = opencl.create_some_context(answers=[open("anser.txt").read()])

string = "polatdemir "
volary = "".join(list(set(string)))
mbedin = {char: volary.index(char) for char in string}

#zero-copy array
def zerocopa(shape, adiid=False, dtype=clypes.half):
    np_dtype = numpy.float16 if dtype == clypes.half else numpy.int32
    host_array = opencl.csvm_empty(coext, shape, np_dtype)  # no queue = uses internal in-order queue
    if adiid:
        host_array[:] = numpy.random.rand(*shape).astype(np_dtype)
    cl_buf = opencl.SVM(host_array)
    cl_buf.shape = shape
    cl_buf.dtype = dtype
    cl_buf.c_array = host_array
    return cl_buf

opt_length = len(string)*3
rank=2
vo_size=len(volary)

weights = zerocopa((rank,vo_size,2), 1)
output = zerocopa((opt_length+1,), 0, clypes.int)
error = zerocopa((1,))
debug = zerocopa((vo_size,2))

output.c_array[0] = mbedin[string[0]]

# Create out-of-order queue after SVM allocations
queue = opencl.CommandQueue(coext, properties=opencl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE)

# lower bound: 1.1 - upper bound: 79
alpha = 79.0
# Reduction macro. Reduces to reddt[0] in log(opspe steps.)
redue = lambda souce, value, fn, case="1": f"""
    if ({case} && locl1 < {next_power_of_2 - vo_size})
        {souce}[{vo_size}+locl1] = {value};
    barrier(CLK_LOCAL_MEM_FENCE);
    if ({case} && locl1%2 == 0)
        reddt[locl0][locl1] = {fn}({souce}[locl1], {souce}[locl1+1]);
    //{( depth := ceil(log2(vo_size)) )}
    {"".join(f"""
    barrier(CLK_LOCAL_MEM_FENCE);
    if ({case} && locl1%{2**(n+1)} == 0)
        reddt[locl0][locl1] = {fn}(reddt[locl0][locl1], reddt[locl0][locl1+{2**n}]);
    """ for n in range(1, depth)) }
    """

thdns = max(rank,3), vo_size

init = f"""
    global half (*weights){"".join(f"[{dimen}]" for dimen in weights.shape[1:])} = _weights;

    int locl0 = get_local_id(0);
    #define rnk_n locl0
    int locl1 = get_local_id(1);
    #define vly_n locl1
    int thd_n = locl1*{thdns[0]} + locl0;

    //{( next_power_of_2 := 2**ceil(log2(vo_size)) )} //next power of 2 from vocab size
    local half temporary[{rank}][{vo_size}];
    local half scors[{next_power_of_2}];
    local half reddt[3][{next_power_of_2}];
    local half tau,taumn,taumx, f[3][{next_power_of_2}]; //data for finding tau in alpha-entmax
    local int converged;
    """
irloop = f"""
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!locl0)
        scors[locl1] = {"+".join(f"temporary[{i}][locl1]" for i in range(rank))} * {alpha-1}h;  // pre-scaled sum of inputs for entmax

    // find tau for alpha entmax:

    //initialize
    barrier(CLK_LOCAL_MEM_FENCE);
    {redue("scors", "-HUGE_VAL", "max", "!locl0")}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!thd_n)
    {{
        taumn = reddt[0][0] - 1;
        taumx = reddt[0][0] - pow({vo_size}.h, {1-alpha}h);
        tau = (taumn + taumx) / 2;
        converged = 0;
    }}
    
    barrier(CLK_LOCAL_MEM_FENCE);
    f[locl0][locl1] = pow(max(0.h, scors[locl1] - tau), {1/(alpha - 1)}h - locl0);
    barrier(CLK_LOCAL_MEM_FENCE);
    {redue("f[locl0]", "0.0h", "add", "locl0==0")}

    /*
    for (int iter = 0; iter < 1; iter++)
    {{
        //compute f, f', f''
        barrier(CLK_LOCAL_MEM_FENCE);
        f[locl0][locl1] = pow(max(0.h, scors[locl1] - tau), {1/(alpha - 1)}h - locl0);
        barrier(CLK_LOCAL_MEM_FENCE);
        {redue("f[locl0]", "0.0h", "add", "locl0==0")}

        barrier(CLK_LOCAL_MEM_FENCE);
        if (!thd_n)
        {{
            half f = reddt[0][0] - 1;
            if (f!=0) //fabs(f) < 0.1)
            {{
                if (f < 0)
                    taumx = tau;  // sum < 1 means tau too high
                else
                    taumn = tau;  // sum > 1 means tau too low
                half ff = reddt[1][0] / {1-alpha}h;
                half fff = reddt[2][0] / {(2-alpha) / (alpha-1)**2}h;

                half h = tau - 2*f*ff / (2*ff*ff - f*fff);

                if (h > taumn || h < taumx)
                    tau = h;
                else
                    tau = (taumn+taumx)/2;
            }}
            else
                converged = 1;
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
        if (converged) break;
    }}
    */
    """

kerns = f"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define add(a,b) ((a)+(b))

kernel void infer (global half* _weights, global int* output)
{{
    constant half random[] = {{{", ".join(f"{numpy.random.rand():f}h" for _ in range(opt_length))}}};
    {init}
    local int cf_rt[{next_power_of_2}];
    if (!locl0 && locl1 < {next_power_of_2 - vo_size})
        cf_rt[{vo_size}+locl1] = 0;
    {{{ "} barrier(CLK_LOCAL_MEM_FENCE); {".join(f"""
        if (locl0 < {rank})
            temporary[locl0][locl1] = weights[locl0][output[{iptnex}]][0] * weights[locl0][locl1][1];
        {irloop}
        if (!locl0 && locl1 < {next_power_of_2 - vo_size})
            f[0][{vo_size}+locl1] = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!locl0 && locl1%2 == 0)
            reddt[0][locl1] = f[0][locl1] + f[0][locl1+1],
            cf_rt[locl1] = random[{iptnex}] * reddt[0][locl1] < f[0][locl1] ? locl1 : locl1+1;
        //{( depth := ceil(log2(vo_size))-1 )}
        {"".join(f"""
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!locl0 && locl1%{2**(n+1)} == 0)
            reddt[0][locl1] = reddt[0][locl1] + reddt[0][locl1+{2**n}],
            cf_rt[locl1] = random[{iptnex}] * reddt[0][locl1] > reddt[0][locl1+{2**n}] ? cf_rt[locl1] : cf_rt[locl1+{2**n}];
        """ for n in range(1, depth+1)) }

        if (!thd_n)
            output[{iptnex+1}] = cf_rt[0];
    """ for iptnex in range(opt_length))}}}
}}
kernel void loss (global half* _weights, char input, char coect, global half* error)
{{
    {init}
    if (locl0 < {rank})
        temporary[locl0][locl1] = weights[locl0][input][0] * weights[locl0][locl1][1];
    {irloop}
    barrier(CLK_LOCAL_MEM_FENCE);

    // alpha-entmax loss
    local half array[{vo_size}];
    if (!locl0)
        array[locl1] = (f[0][locl1] - (locl1==coect)) * scors[locl1] / {alpha-1}h + (f[0][locl1] - pow(f[0][locl1], {alpha}h));
    barrier(CLK_LOCAL_MEM_FENCE);
    {redue("array", "0.0h", "add", "locl0==0")}
    if (!thd_n)
        error[0] = reddt[0][0] / {alpha * (alpha - 1)}h;
}}
kernel void train (global half* _weights, char input, char coect, global half* _debug)
{{
    {init}
    if (locl0 < {rank})
        temporary[locl0][locl1] = weights[locl0][input][0] * weights[locl0][locl1][1];
    {irloop}

    // do not update if the model is already confident enough about the correct class
    local bool erate;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!locl0)
        erate = (1-f[0][coect]) * scors[coect] >= { vo_size * (alpha-1) / alpha**(alpha/(alpha-1)) + 1 }h;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (erate)
        return;

    global half (*debug){"".join(f"[{dimen}]" for dimen in debug.shape[1:])} = (global half (*){"".join(f"[{dimen}]" for dimen in debug.shape[1:])})_debug;
    barrier(CLK_LOCAL_MEM_FENCE);

    local half z_gadien[{vo_size}]; local half w1i_gadien[{rank}][{next_power_of_2}];
    if (locl0=={rank})
        z_gadien[locl1] = f[0][locl1] - (locl1==coect),
        debug[locl1][0] = f[0][locl1];
    barrier(CLK_LOCAL_MEM_FENCE);

    #define leaing 0.5h
    if (locl0<{rank})
    {{
        w1i_gadien[locl0][locl1] = z_gadien[locl1] * weights[locl0][locl1][1];
        weights[locl0][locl1][1] -= z_gadien[locl1] * weights[locl0][input][0] * leaing;
    }}
    barrier(CLK_LOCAL_MEM_FENCE);
    {redue("w1i_gadien[locl0]", "0.0h", "add", f"locl0<{rank}")}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (locl0<{rank})
        weights[locl0][input][0] -= reddt[locl0][0] * leaing;
}}
"""

print(kerns)
print("building kernels...")
prg = opencl.Program(coext, kerns).build()
infer = prg.infer
loss = prg.loss
train = prg.train

print(f"volary: *{volary}*")

for _ in range(444):
    losses = []
    for ipt,coect in random.sample([string[nex] + string[(nex+1)%len(string)] for nex in range(len(string))], len(string)):
        #run kernels
        infer(queue, thdns, None, weights, output)
        loss(queue, thdns, None, weights, clypes.char(mbedin[ipt]), clypes.char(mbedin[coect]), error)
        train(queue, thdns, None, weights, clypes.char(mbedin[ipt]), clypes.char(mbedin[coect]), debug)
        queue.finish()
        losses.append(error.c_array[0])
        ##
        try:
            decoded = ''.join(volary[output.c_array[i]] for i in range(opt_length+1))
        except IndexError:
            print(f"IndexError with output.c_array: {output.c_array}")
            print(f"train Debug: \n{debug.c_array}")
            break
        #print(f"inference sequence {output.c_array}")
        #print(f"Weights after training \n{weights.c_array}")
    print(f"decoded output sequence: {decoded} error:{sum(losses)}")
    if all(lossv <= -99 for lossv in losses):
        print(f"volary: *{volary}*")
        for nex in range(len(string)):
            train(queue, thdns, None, weights, clypes.char(mbedin[string[nex]]), clypes.char(mbedin[string[(nex+1)%len(string)]]), debug).wait()
            print(f"train Debug: \n{debug.c_array}")
        break
print(f"volary: *{volary}*")
for nex in range(len(string)):
    train(queue, thdns, None, weights, clypes.char(mbedin[string[nex]]), clypes.char(mbedin[string[(nex+1)%len(string)]]), debug).wait()
    print(f"train Debug: \n{debug.c_array}")
