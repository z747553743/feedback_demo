# Firewall 示例项目 — 产品与技术说明

本文档基于 `example_code/firewall` 仓库源码与配置，说明该产品的定位、功能、架构、使用方式及实现细节与已知限制。

---

## 1. 产品概述

本项目是一个**教学/演示用**的 Linux **内核态 + 用户态**防火墙原型：

- **内核模块**（`kernel_firewall_mod.c`）通过 Linux **Netfilter** 在 IPv4 的 `LOCAL_IN`、`LOCAL_OUT`、`FORWARD` 三个钩子点拦截数据包，按规则链决定 **放行（ACCEPT）** 或 **丢弃（DROP）**。
- **用户态程序**（`firewall.c`）通过 **Netlink** 与内核模块通信，下发**开关防火墙**、**增删规则**等命令。
- 规则以**链表**形式分别维护在 **INPUT / OUTPUT / FORWARD** 三条链上，匹配时采用**首条命中即生效**的策略。

原作者说明见仓库内 `README.md`：基于 Netfilter 的防火墙，包含内核与用户程序（作者 ZengLiangwei）。

---

## 2. 目标用户与典型场景

| 场景 | 说明 |
|------|------|
| 操作系统/网络安全课程实验 | 理解 Netfilter 钩子、内核模块、Netlink 用户态–内核态通信 |
| 防火墙规则模型入门 | 类比 iptables 的链（INPUT/OUTPUT/FORWARD）与 `-A/-D/-p/-s/-d/-j` 等参数风格 |
| 二次开发基线 | 在现有链表匹配逻辑上扩展协议、日志、持久化等 |

**不适用**于生产环境高安全、高性能、合规审计等要求；代码中可见 API 版本、错误处理与规则持久化均未按生产标准完备实现。

---

## 3. 功能清单

### 3.1 防火墙总开关

- 用户态通过 **`-m on`** / **`-m off`** 控制内核中的布尔变量 `firewall_switch`。
- **`firewall_switch == false`** 时，三个钩子函数直接 **`NF_ACCEPT`**，不执行规则匹配。
- **`firewall_switch == true`** 时，对经过对应钩子的报文解析五元组相关信息后，在对应链上查找规则。

默认加载模块后 **`firewall_switch` 为关闭**（`kernel_operate.h` 中初始化为 `false`），需用户显式 `-m on` 启用过滤。

### 3.2 三条规则链与 Netfilter 钩子对应关系

| 用户态链名 | 内核链表头 | Netfilter 钩子 |
|------------|------------|----------------|
| INPUT | `in_chain_head` | `NF_INET_LOCAL_IN` |
| OUTPUT | `out_chain_head` | `NF_INET_LOCAL_OUT` |
| FORWARD | `forward_chain_head` | `NF_INET_FORWARD` |

钩子优先级均为 **`NF_IP_PRI_FIRST`**（尽早处理）。

### 3.3 规则匹配字段

每条规则在内部用 `struct rule_chain` 表示，包含：

- **源 IP / 掩码**、**目的 IP / 掩码**（支持命令行中的 `x.x.x.x/前缀长度` 形式，由前缀长度转换为掩码）
- **协议**：TCP、UDP、ICMP（`IPPROTO_TCP` / `IPPROTO_UDP` / `IPPROTO_ICMP`）
- **源端口**、**目的端口**（通过用户态参数 **`-i`**、**`-o`** 传入，见下文「参数语义」）
- **策略**：`ACCEPT` 或 `DROP`

匹配逻辑（`lib/rule_pattern.h`）要点：

- 协议字段为 **0** 时表示**不限制协议**（与任意 `proto_info.proto` 匹配）。
- 端口字段为 **0** 表示**不限制**该侧端口。
- IP 比较采用 **(报文地址 & 规则掩码) 与 (规则网络地址 & 规则掩码)** 一致则匹配。
- **从链头开始顺序扫描**，**第一条完全匹配的规则**决定 `FW_ACCEPT` 或 `FW_DROP`。
- **若整条链无匹配**，`search_rule_chain` 返回 **`FW_ACCEPT`**（默认放行未命中规则的流量）。

### 3.4 用户态命令（与 iptables 风格部分相似）

解析入口：`user/command_parse.h` 中 `get_command_info()`，使用 `getopt` 解析。

| 参数 | 含义（本项目中） |
|------|------------------|
| **`-m on` / `-m off`** | 打开 / 关闭防火墙总开关（`todo` 为 `SWITCH_ON` / `SWITCH_OFF`） |
| **`-A` / `-D` / `-I`** | 规则操作：**增加**、**删除**、**插入**（链名：`INPUT` / `OUTPUT` / `FORWARD`） |
| **`-p tcp\|udp\|icmp`** | 协议 |
| **`-s` / `-d`** | 源/目的地址，支持 `a.b.c.d` 或 `a.b.c.d/前缀长度` |
| **`-i` / `-o`** | **源端口** / **目的端口**（数值），**不是** iptables 里的入站/出站网卡名 |
| **`-j ACCEPT` / `-j DROP`** | 动作 |

**注意**：`struct msg_command` 默认 `todo = CHAIN_OPERATE`，即普通增删规则走 `CHAIN_OPERATE` 分支；仅 `-m` 会改变 `todo` 为开关类型。

### 3.5 用户态与内核通信

- **Netlink** 协议族类型：`USER_MSG = NETLINK_USER + 1（数值为 23）`（`NETLINK_USER` 定义为 22）。
- 用户态绑定 **`nl_pid = 50`**，与内核 `netlink_unicast(..., USER_PORT, ...)`（`USER_PORT` 亦为 50）对应。
- 用户态将 `struct msg_command` 整体拷贝到 Netlink 消息载荷发往内核；内核处理后在 `recv_data_from_kernel` 中打印返回字符串（如 `"ok"`、`"switch on"`、`"error"` 等）。

### 3.6 内核侧对命令的分支处理（`kernel/kernel_netlink.h`）

- **`SWITCH_ON` / `SWITCH_OFF`**：调用 `firewall_switch_on()` / `firewall_switch_off()`，并向用户态回传英文状态串。
- **`CHAIN_OPERATE`**：调用 `chain_operate(&command->info)`，成功回传 `"ok"`，失败回传 `"error"`。
- **`CHAIN_CHECK`**：代码中预留分支，**当前为空实现**。

---

## 4. 工程结构与模块职责

```
firewall/
├── Makefile                 # 编译内核模块与用户程序；install/uninstall 加载卸载 .ko
├── firewall.c               # 用户态入口：解析命令 → Netlink 收发包
├── kernel_firewall_mod.c    # 内核模块：注册 Netfilter 钩子、初始化 Netlink
├── rule.conf                # 示例命令行（注释说明用途），非自动加载逻辑
├── lib/
│   ├── command.h            # 命令结构体、错误码、链/操作/策略宏
│   ├── proto_analysis.h     # 从 sk_buff 提取 IP/TCP/UDP 信息
│   ├── rule_chain.h         # 规则链表与增删查
│   └── rule_pattern.h       # 规则与报文特征匹配、链上搜索
├── kernel/
│   ├── kernel_netlink.h     # Netlink 创建、收命令、向用户态回复
│   ├── kernel_operate.h     # 防火墙开关、按 command_info 增删链上规则
│   └── kernel_log_io.h      # 内核读文件行（含对 rule.conf 的演示式读取，见下文）
└── user/
    ├── command_parse.h      # getopt 解析命令行
    └── user_netlink.h       # 用户态 Netlink socket 与收发
```

---

## 5. 构建、安装与运行要点

### 5.1 编译（`Makefile`）

- 内核模块：依赖本机 **`/usr/src/linux-headers-$(uname -r)`**，在模块目录执行 `make` 生成 `kernel_firewall_mod.ko`。
- 用户程序：`gcc -o firewall firewall.c`（头文件为相对路径包含，需在项目根目录编译）。

### 5.2 加载与使用顺序（逻辑上）

1. **`insmod kernel_firewall_mod.ko`**（或 `make install`，以 Makefile 为准）。
2. 运行 **`./firewall -m on`** 开启过滤（否则所有包放行）。
3. 使用 **`-A`** 添加规则，**`-D`** 删除规则（参数需与添加时一致才能删除）。

### 5.3 示例配置 `rule.conf`

文件中三条示例行演示了与本工具参数风格一致的写法，例如：

- 对 INPUT 链：源网段 + TCP + 源端口 80 → DROP  
- 对 OUTPUT 链：ICMP 到某网段 → DROP  
- 对 OUTPUT 链：TCP 到某网段、目的端口 443 → DROP  

**说明**：`kernel/kernel_log_io.h` 中存在按行读取 `rule.conf` 并 `printk` 的演示代码，但**在当前 `kernel_firewall_mod.c` 中未调用**；因此**不会自动**根据该文件装载规则。若需“配置文件驱动”，需要自行在用户态循环解析后通过 Netlink 下发，或在内核初始化中接好解析与 `chain_operate` 逻辑。

---

## 6. 实现细节与行为说明

### 6.1 报文解析（`proto_analysis.h`）

- 从 IPv4 头读取协议、源/目的地址；对 **TCP/UDP** 解析源/目的端口。
- **ICMP** 未在 `get_protocol` 中填写端口字段，端口保持 **0**；规则中若对 ICMP 配了非 0 端口条件，可能与实际报文不一致（需使用者知晓）。

### 6.2 钩子函数中的默认返回值（`kernel_firewall_mod.c`）

- 每个钩子在 `switch(search_rule_chain(...))` 之后还有 **`return NF_DROP`**。在当前 `search_rule_chain` **仅返回 `FW_ACCEPT` 或 `FW_DROP`** 的前提下，该语句实际为**防御性/不可达**代码；若未来扩展返回值，需同步修改此处逻辑。

### 6.3 与 iptables 的差异（重要）

- **`-i` / `-o`** 在本项目中表示 **源端口 / 目的端口**，与 iptables 的 **入站/出站接口** 含义不同。
- **`-I`（插入）** 虽在用户态解析出 `COMMAND_INSERT`，但 **`chain_operate()` 仅实现 `COMMAND_ADD` 与 `COMMAND_DELETE`**，**未调用** `insert_rule_chain()`；插入语义**未真正生效**，等效于未支持或需自行补全。

### 6.4 其他代码层注意事项

- `lib/command.h` 末尾 `struct msg_ret` 定义**缺少分号**，若单独严格编译可能报错（视编译单元包含情况而定）。
- `kernel_log_io.h` 使用 `set_fs` / `get_fs` 等在内核较新版本中已移除或变更，**仅适用于旧内核教学环境**。
- Netfilter 注册接口在较新内核中推荐使用 `nf_register_net_hook` 等，本仓库为传统 `nf_register_hook` 风格。

---

## 7. 产品级结论：能力边界与改进方向

**已具备能力**：IPv4 上基于五条信息（源/目的地址与掩码、协议、源/目的端口）的链式规则；总开关；用户态 Netlink 配置；INPUT/OUTPUT/FORWARD 三向过滤。

**当前限制（从源码可直接归纳）**：

- 规则仅存于内存，**卸载模块或重启后丢失**（无持久化）。
- **INSERT**、**CHAIN_CHECK** 未完整实现。
- **无连接跟踪**、无 NAT、无丰富日志与计数器。
- 与 modern Linux 内核 API、安全模块协作未覆盖。

**可演进方向（产品化时常见需求）**：规则持久化与校验、与 `nftables`/`iptables` 的互斥说明、完整错误码与审计日志、IPv6、性能测试与锁粒度优化等。

---

## 8. 文档版本说明

- 文档依据仓库内源码与 `rule.conf`、`README.md`、`Makefile` 整理。
- 若后续修改源码，请以实际代码为准同步更新本文档。
