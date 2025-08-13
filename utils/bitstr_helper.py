def msg2str(msg):
    return "".join([('1' if bit else '0') for bit in msg])

def str2msg(msg_str):
    return [bit == '1' for bit in msg_str]